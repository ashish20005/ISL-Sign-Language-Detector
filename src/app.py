"""
Phase 5: the real-time bilingual ISL translator.

Whole pipeline, every frame:
    Capture   read a webcam frame (OpenCV), mirror it
    Landmarks MediaPipe -> 126 numbers, appended to a sliding window of 30 frames
    Recognition  when the window is full, the LSTM gives one probability per sign
    Smoothing    accept a sign only if it is confident AND stable (see PredictionSmoother)
    Mapping   label -> English + Malayalam (signs.json)
    Language  a local LLM (src/llm.py) turns the words into a sentence (EN + ML)
    Display   feed + hand skeleton + current sign + two subtitle lines (EN / ML)

Keys:  q quit   c clear sentence   space pause/resume   s save screenshot
       t speak the sentence aloud (offline, Windows voices; see src/speech.py)

Run:  .venv\\Scripts\\python src\\app.py
"""

import argparse
import json
import os
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


# ======================================================================
# Logic that doesn't need a webcam (unit-tested in tests/test_app.py)
# ======================================================================

class PredictionSmoother:
    """
    Turns a noisy stream of model outputs into clean, one-off sign events.

    A sign is accepted only when ALL of these hold:
      1. its probability >= threshold (the model is confident),
      2. it has won `stable` predictions in a row (not a one-frame flicker),
      3. it isn't the idle 'nothing' class,
      4. it isn't the same as the last accepted sign (no "water water water").
    Seeing 'nothing' steadily resets rule 4, so a sign CAN be repeated if
    the signer lowers their hands in between.
    """

    def __init__(self, labels, threshold=config.CONFIDENCE_THRESHOLD,
                 stable=config.STABLE_PREDICTIONS, idle_label=config.IDLE_LABEL):
        """
        Args:
            labels: list of label strings in model-output order.
            threshold: minimum probability (0-1) to count a prediction.
            stable: how many consecutive wins are needed.
            idle_label: name of the "no sign" class.
        """
        self.labels = list(labels)
        self.threshold = threshold
        self.stable = stable
        self.idle_label = idle_label
        self.reset()

    def reset(self):
        """Forget all history (used when the sentence is cleared)."""
        self.candidate = None     # label currently on a winning streak
        self.streak = 0           # length of that streak
        self.last_emitted = None  # last sign added to the sentence

    def update(self, probabilities):
        """
        Feed one model output.

        Args:
            probabilities: (num_classes,) array from the model's softmax.
        Returns:
            (accepted, label, confidence):
              accepted   — the label string if a new sign was accepted now, else None
              label      — the current top label (for the on-screen display)
              confidence — its probability (float)
        """
        best = int(np.argmax(probabilities))
        label, confidence = self.labels[best], float(probabilities[best])

        if confidence < self.threshold:
            self.candidate, self.streak = None, 0
            return None, label, confidence

        if label == self.candidate:
            self.streak += 1
        else:
            self.candidate, self.streak = label, 1

        if self.streak < self.stable:
            return None, label, confidence

        if label == self.idle_label:
            self.last_emitted = None          # hands down: allow repeating a word
            return None, label, confidence
        if label == self.last_emitted:
            return None, label, confidence

        self.last_emitted = label
        return label, label, confidence


class SentenceBuffer:
    """Keeps the running sentence in both languages."""

    def __init__(self, max_words=config.MAX_SENTENCE_WORDS):
        """
        Args:
            max_words: only this many recent words are shown on screen.
        """
        self.max_words = max_words
        self.english, self.malayalam = [], []

    def add(self, english, malayalam):
        """Append one word (or phrase) in both languages."""
        self.english.append(english)
        self.malayalam.append(malayalam)

    def clear(self):
        """Empty the sentence."""
        self.english, self.malayalam = [], []

    def recent_english(self):
        """The English words shown on screen (the last max_words), as a list."""
        return self.english[-self.max_words:]

    def lines(self):
        """
        Text for the two subtitle lines.

        Returns:
            (english_line, malayalam_line) — the last max_words words, space-joined.
        """
        return (" ".join(self.english[-self.max_words:]),
                " ".join(self.malayalam[-self.max_words:]))


class FpsCounter:
    """Smoothed frames-per-second, plus an overall average for the report."""

    def __init__(self, smoothing=0.9):
        """Args: smoothing — 0..1, higher = steadier number on screen."""
        self.smoothing = smoothing
        self.fps = 0.0
        self.frames = 0
        self.start = self.last = time.perf_counter()

    def tick(self):
        """
        Call once per frame.

        Returns:
            float, current smoothed FPS.
        """
        now = time.perf_counter()
        instant = 1.0 / max(now - self.last, 1e-6)
        self.fps = instant if self.frames == 0 else (
            self.smoothing * self.fps + (1 - self.smoothing) * instant)
        self.last = now
        self.frames += 1
        return self.fps

    def average(self):
        """Average FPS since the counter was created."""
        elapsed = time.perf_counter() - self.start
        return self.frames / elapsed if elapsed > 0 else 0.0


# ======================================================================
# The live app
# ======================================================================

def draw_ui(frame, current, confidence, sentence, fps, paused, window_fill, demo=False):
    """
    Draw everything on top of the camera image.

    Args:
        frame: BGR image (already has the hand skeleton drawn).
        current: label currently predicted (str or None).
        confidence: its probability (float).
        sentence: (english_line, malayalam_line).
        fps: float.
        paused: bool.
        window_fill: how many of the 30 frames are collected so far (int).
        demo: True in --demo mode (shows a "no model" status).
    Returns:
        new BGR image.
    """
    import cv2
    from src.render import draw_lines

    h, w = frame.shape[:2]
    # dark bars: top for status, bottom for subtitles
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 44), (0, 0, 0), -1)
    cv2.rectangle(overlay, (0, h - 96), (w, h), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    if paused:
        status = "PAUSED (space to resume)"
    elif demo:
        status = "DEMO - no model (keys 1-5 add words)"
    elif window_fill < config.SEQ_LEN:
        status = f"Collecting frames {window_fill}/{config.SEQ_LEN}"
    elif current is None or current == config.IDLE_LABEL:
        status = "Waiting for a sign..."
    else:
        status = f"Sign: {current}  ({confidence * 100:.0f}%)"
    good = confidence >= config.CONFIDENCE_THRESHOLD
    status_color = (0, 220, 0) if good and current not in (None, config.IDLE_LABEL) else (255, 255, 255)

    english, malayalam = sentence
    return draw_lines(frame, [
        (status, (12, 8), 24, status_color, False),
        (f"FPS {fps:4.1f}", (w - 110, 8), 24, (0, 255, 255), False),
        (english or "(sentence will appear here)", (12, h - 90), 28, (255, 255, 255), False),
        (malayalam, (12, h - 50), 28, (0, 255, 255), True),
    ])


def parse_args(argv=None):
    """Command-line options."""
    p = argparse.ArgumentParser(description="Real-time ISL -> English + Malayalam.")
    p.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    p.add_argument("--threshold", type=float, default=config.CONFIDENCE_THRESHOLD)
    p.add_argument("--stable", type=int, default=config.STABLE_PREDICTIONS)
    p.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    p.add_argument("--no-llm", action="store_true",
                   help="don't use the LLM; show the raw words (see src/llm.py)")
    p.add_argument("--demo", action="store_true",
                   help="preview the UI without a trained model (no recognition; "
                        "keys 1-5 add sample words)")
    return p.parse_args(argv)


# Words the demo mode can add with keys 1-5, to preview the subtitles
DEMO_WORDS = ["hello", "thank_you", "water", "help", "doctor"]


def run(args):
    """
    Open the webcam and run the translator until the user presses q.

    Args:
        args: Namespace from parse_args().
    """
    import cv2
    import keras

    from src.landmarks import LandmarkExtractor
    from src.llm import SentenceRefiner
    from src.speech import Speaker
    from src.translator import Translator

    translator = Translator()
    if args.demo:
        # UI preview: no model, so no recognition
        model, labels = None, config.SIGNS
    else:
        model_path = args.models_dir / config.MODEL_PATH.name
        if not model_path.exists():
            sys.exit(f"No trained model at {model_path}. Run src/train.py first, "
                     "or use --demo to preview the UI.")
        model = keras.models.load_model(model_path)
        labels = json.loads((args.models_dir / config.LABELS_PATH.name).read_text(encoding="utf-8"))
    translator.check_labels(labels)

    smoother = PredictionSmoother(labels, threshold=args.threshold, stable=args.stable)
    sentence = SentenceBuffer()
    fps = FpsCounter()
    speaker = Speaker()
    refiner = SentenceRefiner(enabled=config.LLM_ENABLED and not args.no_llm)
    print(f"LLM ({config.LLM_MODEL}): {refiner.start()}")
    window = deque(maxlen=config.SEQ_LEN)     # sliding window of the last 30 frames
    current, confidence = None, 0.0
    paused = False
    frame_no = 0

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    if not cap.isOpened():
        sys.exit("Could not open the webcam. Is another app using it?")
    config.SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Running. Keys: q quit | c clear | space pause | s screenshot | t speak")
    if not speaker.enabled:
        print("(Text-to-speech unavailable on this computer; 't' does nothing.)")
    if args.demo:
        print("DEMO MODE: no recognition. Press 1-5 to add sample words:",
              ", ".join(f"{i + 1}={w}" for i, w in enumerate(DEMO_WORDS)))
        for word in DEMO_WORDS[:2]:                    # start with a sample sentence
            sentence.add(*translator.translate(word))
    with LandmarkExtractor() as extractor:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Lost the webcam feed.")
                break
            frame = cv2.flip(frame, 1)                      # mirror view

            if not paused:
                features, results = extractor.process(frame)
                extractor.draw(frame, results)
                window.append(features)
                frame_no += 1
                # Predict when the window is full (every PREDICT_EVERY frames to save CPU)
                if (model is not None and len(window) == config.SEQ_LEN
                        and frame_no % config.PREDICT_EVERY == 0):
                    batch = np.array(window, dtype=np.float32)[np.newaxis]
                    # predict_on_batch is ~4 ms; calling model(batch) directly
                    # runs the LSTM step by step in Python and takes ~200 ms
                    probs = model.predict_on_batch(batch)[0]
                    accepted, current, confidence = smoother.update(probs)
                    if accepted:
                        sentence.add(*translator.translate(accepted))

            # Both lines: the LLM's sentences once ready, else the raw words
            english, malayalam = sentence.lines()
            refiner.request(sentence.recent_english())   # runs in the background
            reply = refiner.result(sentence.recent_english())
            if reply is not None:
                english = reply["en"] or english
                malayalam = reply["ml"] or malayalam
            frame = draw_ui(frame, current, confidence, (english, malayalam),
                            fps.tick(), paused, len(window), demo=args.demo)
            cv2.imshow("ISL Translator (q quit, c clear, space pause, s screenshot, t speak)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                sentence.clear()
                smoother.reset()
            elif key == ord(" "):
                paused = not paused
                window.clear()                              # don't mix old and new frames
                smoother.reset()
            elif key == ord("s"):
                path = config.SCREENSHOTS_DIR / f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.png"
                cv2.imwrite(str(path), frame)
                print(f"Saved {path}")
            elif key == ord("t"):
                speaker.say(english, malayalam)
            elif args.demo and ord("1") <= key < ord("1") + len(DEMO_WORDS):
                sentence.add(*translator.translate(DEMO_WORDS[key - ord("1")]))

    speaker.stop()
    cap.release()
    cv2.destroyAllWindows()

    # Record the average FPS for evaluate.py / the project report
    stats = {"average_fps": round(fps.average(), 2), "frames": fps.frames,
             "date": datetime.now().isoformat(timespec="seconds")}
    config.APP_FPS_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.APP_FPS_PATH.write_text(json.dumps(stats, indent=2))
    print(f"Average FPS: {stats['average_fps']} over {stats['frames']} frames "
          f"(saved to {config.APP_FPS_PATH})")


if __name__ == "__main__":
    run(parse_args())
