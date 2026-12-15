"""
Landmarks stage: turn one webcam frame into one fixed-length feature vector.

Pipeline position:  Capture -> [Landmarks] -> Recognition -> Mapping -> Display

MediaPipe Hands finds up to two hands and gives 21 (x, y, z) points per hand.
We always produce a vector of the same length (126 by default):

    [ left hand: 21 x 3 = 63 numbers | right hand: 21 x 3 = 63 numbers | (optional pose) ]

A hand that is not visible is filled with zeros, so the length never changes.

IMPORTANT: frames should be mirrored (cv2.flip(frame, 1)) before calling
LandmarkExtractor.process(). MediaPipe's "Left"/"Right" labels assume a
mirrored selfie view, and every part of the project (recording, live app,
video import) must feed frames the same way so the features stay consistent.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

# Allow "import config" when this file is run from inside src/
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

# Landmark indices used for normalisation (MediaPipe hand model numbering)
WRIST = 0
MIDDLE_FINGER_MCP = 9      # knuckle at the base of the middle finger

# Pose indices for normalising the optional body points
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12


# ======================================================================
# Pure maths helpers (no MediaPipe needed, easy to unit test)
# ======================================================================

def normalise_hand(points):
    """
    Make hand landmarks independent of where the hand is and how big it looks.

    1. Translate: subtract the wrist so the wrist becomes (0, 0, 0).
       -> the same hand shape anywhere in the frame gives the same numbers.
    2. Scale: divide by the wrist-to-middle-knuckle distance (the "hand size").
       -> the same hand shape near or far from the camera gives the same numbers.

    Args:
        points: (21, 3) array of raw MediaPipe (x, y, z) values.
    Returns:
        (21, 3) float32 array. All zeros if the hand size is zero
        (which only happens for an empty/missing hand).
    """
    points = np.asarray(points, dtype=np.float32)
    centred = points - points[WRIST]
    hand_size = np.linalg.norm(centred[MIDDLE_FINGER_MCP])
    if hand_size < 1e-6:
        return np.zeros_like(centred)
    return centred / hand_size


def normalise_pose(points):
    """
    Normalise upper-body pose points relative to the shoulders.

    Origin = midpoint between the shoulders, scale = shoulder width.
    Only used when config.USE_POSE is True.

    Args:
        points: (33, 3) array of all MediaPipe Pose landmarks.
    Returns:
        (len(config.POSE_LANDMARKS), 3) float32 array.
    """
    points = np.asarray(points, dtype=np.float32)
    centre = (points[LEFT_SHOULDER] + points[RIGHT_SHOULDER]) / 2
    width = np.linalg.norm(points[LEFT_SHOULDER] - points[RIGHT_SHOULDER])
    selected = points[config.POSE_LANDMARKS] - centre
    if width < 1e-6:
        return np.zeros_like(selected)
    return selected / width


def build_feature_vector(left_hand=None, right_hand=None, pose=None):
    """
    Join the two hands (and optional pose) into one flat vector.

    Args:
        left_hand:  (21, 3) raw points, or None if not detected.
        right_hand: (21, 3) raw points, or None if not detected.
        pose:       (33, 3) raw pose points, or None. Ignored unless
                    config.USE_POSE is True.
    Returns:
        (config.NUM_FEATURES,) float32 vector — 126 numbers by default.
        Missing parts are zeros.
    """
    def hand_part(hand):
        """One hand -> 63 normalised numbers, or 63 zeros if it is missing."""
        if hand is None:
            return np.zeros(config.HAND_FEATURES, dtype=np.float32)
        return normalise_hand(hand).flatten()

    parts = [hand_part(left_hand), hand_part(right_hand)]
    if config.USE_POSE:
        if pose is None:
            parts.append(np.zeros(config.POSE_FEATURES, dtype=np.float32))
        else:
            parts.append(normalise_pose(pose).flatten())
    return np.concatenate(parts).astype(np.float32)


def hand_coverage(sequence):
    """
    Fraction of frames in which at least one hand was detected.

    Used to throw away bad samples (e.g. the signer's hands were out of view).

    Args:
        sequence: (T, config.NUM_FEATURES) array of feature vectors.
    Returns:
        float between 0.0 (no hands in any frame) and 1.0 (hands in every frame).
    """
    sequence = np.asarray(sequence)
    if len(sequence) == 0:
        return 0.0
    hands = sequence[:, :2 * config.HAND_FEATURES]
    return float(np.mean(np.any(hands != 0, axis=1)))


def _landmarks_to_array(landmark_list):
    """Convert a MediaPipe landmark list into an (N, 3) NumPy array."""
    return np.array([[lm.x, lm.y, lm.z] for lm in landmark_list.landmark],
                    dtype=np.float32)


# ======================================================================
# MediaPipe wrapper
# ======================================================================

class LandmarkExtractor:
    """
    Wraps MediaPipe so the rest of the project only sees NumPy vectors.

    Usage:
        with LandmarkExtractor() as extractor:
            features, results = extractor.process(frame)
            extractor.draw(frame, results)
    """

    def __init__(self, static_image_mode=False):
        """
        Args:
            static_image_mode: False for video/webcam (faster: tracks hands
                between frames). True treats every frame as a new photo.
        """
        import mediapipe as mp   # imported here so tests of the maths don't need it

        self._mp_hands = mp.solutions.hands
        self._mp_pose = mp.solutions.pose
        self._drawing = mp.solutions.drawing_utils
        self._styles = mp.solutions.drawing_styles

        self._hands = self._mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=2,
            model_complexity=1,
            # 0.7, not 0.5: stops lips/face being detected as a hand (see config.py)
            min_detection_confidence=config.MIN_HAND_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )
        self._pose = None
        if config.USE_POSE:
            self._pose = self._mp_pose.Pose(
                static_image_mode=static_image_mode,
                model_complexity=0,     # fastest pose model
                min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
            )

    def process(self, frame_bgr):
        """
        Find landmarks in one frame and turn them into a feature vector.

        Args:
            frame_bgr: BGR image (H, W, 3) from OpenCV, already mirrored.
        Returns:
            (features, results):
              features — (config.NUM_FEATURES,) float32 vector
              results  — dict with the raw MediaPipe outputs, used by draw()
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False          # small speed-up in MediaPipe
        hand_results = self._hands.process(rgb)
        pose_results = self._pose.process(rgb) if self._pose else None

        left, right = None, None
        if hand_results.multi_hand_landmarks:
            for hand_lms, handedness in zip(hand_results.multi_hand_landmarks,
                                            hand_results.multi_handedness):
                points = _landmarks_to_array(hand_lms)
                label = handedness.classification[0].label   # "Left" or "Right"
                # If MediaPipe labels both hands the same, put the second
                # one in whichever slot is still free.
                if label == "Left" and left is None:
                    left = points
                elif label == "Right" and right is None:
                    right = points
                elif left is None:
                    left = points
                elif right is None:
                    right = points

        pose = None
        if pose_results is not None and pose_results.pose_landmarks:
            pose = _landmarks_to_array(pose_results.pose_landmarks)

        features = build_feature_vector(left, right, pose)
        results = {"hands": hand_results, "pose": pose_results}
        return features, results

    def draw(self, frame_bgr, results):
        """
        Draw the detected hand (and pose) skeletons onto the frame, in place.

        Args:
            frame_bgr: BGR image to draw on.
            results:   the dict returned by process().
        Returns:
            None (the frame is modified directly).
        """
        hand_results = results.get("hands")
        if hand_results is not None and hand_results.multi_hand_landmarks:
            for hand_lms in hand_results.multi_hand_landmarks:
                self._drawing.draw_landmarks(
                    frame_bgr, hand_lms, self._mp_hands.HAND_CONNECTIONS,
                    self._styles.get_default_hand_landmarks_style(),
                    self._styles.get_default_hand_connections_style(),
                )
        pose_results = results.get("pose")
        if pose_results is not None and pose_results.pose_landmarks:
            self._drawing.draw_landmarks(
                frame_bgr, pose_results.pose_landmarks,
                self._mp_pose.POSE_CONNECTIONS,
            )

    @staticmethod
    def hands_detected(features):
        """
        Count how many hands are present in a feature vector.

        Args:
            features: (config.NUM_FEATURES,) vector from process().
        Returns:
            int 0, 1 or 2.
        """
        left = features[:config.HAND_FEATURES]
        right = features[config.HAND_FEATURES:2 * config.HAND_FEATURES]
        return int(np.any(left)) + int(np.any(right))

    def close(self):
        """Release MediaPipe resources."""
        self._hands.close()
        if self._pose:
            self._pose.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    # Webcam check: python src/landmarks.py  (press q to quit)
    import time

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        sys.exit("Could not open the webcam.")
    prev = time.time()
    with LandmarkExtractor() as extractor:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)                     # mirror view
            features, results = extractor.process(frame)
            extractor.draw(frame, results)
            now = time.time()
            fps = 1.0 / max(now - prev, 1e-6)
            prev = now
            info = (f"hands: {extractor.hands_detected(features)}  "
                    f"features: {features.shape[0]}  FPS: {fps:.1f}")
            cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)
            cv2.imshow("Landmarks check (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()
