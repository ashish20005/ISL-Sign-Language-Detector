"""
Central configuration for the ISL translator.

Every constant the project uses (sequence length, feature sizes, paths,
thresholds) lives here, so there is exactly one place to change a setting.
"""

from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"              # recorded keypoint sequences (.npy)
RAW_DIR = ROOT_DIR / "raw"                # downloaded videos (e.g. INCLUDE)
MODELS_DIR = ROOT_DIR / "models"          # trained model + label list
REPORTS_DIR = ROOT_DIR / "reports"        # plots and metrics
FONTS_DIR = ROOT_DIR / "assets" / "fonts"
SIGNS_JSON = ROOT_DIR / "signs.json"      # label -> {"en": ..., "ml": ...}

MODEL_PATH = MODELS_DIR / "isl_lstm.keras"
LABELS_PATH = MODELS_DIR / "labels.json"
MALAYALAM_FONT = FONTS_DIR / "NotoSansMalayalam-Regular.ttf"
FRIBIDI_DIR = ROOT_DIR / "assets" / "fribidi"   # libfribidi-0.dll for Malayalam shaping on Windows

# ---------------------------------------------------------------- features
NUM_HAND_LANDMARKS = 21                   # MediaPipe gives 21 points per hand
COORDS_PER_LANDMARK = 3                   # x, y, z
HAND_FEATURES = NUM_HAND_LANDMARKS * COORDS_PER_LANDMARK   # 63 per hand

# Optional upper-body pose points (off by default). These are MediaPipe Pose
# landmark indices: 0 nose, 11/12 shoulders, 13/14 elbows, 15/16 wrists.
USE_POSE = False
POSE_LANDMARKS = [0, 11, 12, 13, 14, 15, 16]
POSE_FEATURES = len(POSE_LANDMARKS) * COORDS_PER_LANDMARK if USE_POSE else 0

# Left hand (63) + right hand (63) [+ pose] = 126 by default
NUM_FEATURES = 2 * HAND_FEATURES + POSE_FEATURES

# ---------------------------------------------------------------- sequences
SEQ_LEN = 30                              # frames per sign sample
DEFAULT_NUM_SEQUENCES = 30                # samples to record per sign

# ---------------------------------------------------------------- vocabulary
IDLE_LABEL = "nothing"                    # "no sign" class, never shown
SIGNS = [
    "hello", "thank_you", "yes", "no", "please", "sorry", "help",
    "water", "food", "doctor", "good", "name", "family", "where",
    IDLE_LABEL,
]

# ---------------------------------------------------------------- MediaPipe
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# ---------------------------------------------------------------- real-time app
CONFIDENCE_THRESHOLD = 0.8                # min probability to accept a sign
STABLE_PREDICTIONS = 5                    # same sign must win this many times in a row
CAMERA_INDEX = 0                          # default webcam
