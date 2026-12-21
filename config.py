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
SPLIT_PATH = MODELS_DIR / "split.json"    # which files went to train/val/test
APP_FPS_PATH = REPORTS_DIR / "app_fps.json"   # written by app.py, read by evaluate.py
SCREENSHOTS_DIR = REPORTS_DIR / "screenshots"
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

# ---------------------------------------------------------------- data collection
COUNTDOWN_FIRST = 5                       # seconds before the first sample of a sign
COUNTDOWN_BETWEEN = 2                     # seconds between later samples
MIN_HAND_COVERAGE = 0.5                   # a sign sample must show hands in >= 50% of frames

# ---------------------------------------------------------------- dataset sources
INCLUDE_PREFIX = "include_"               # data/<sign>/include_<n>.npy came from INCLUDE
SOURCE_OWN = "own"
SOURCE_INCLUDE = "include"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
VIDEO_MAX_WIDTH = 640                     # shrink big videos for faster landmark extraction

# ---------------------------------------------------------------- training
RANDOM_SEED = 42
TEST_FRACTION = 0.15                      # 70 / 15 / 15 split
VAL_FRACTION = 0.15
AUGMENT_COPIES = 2                        # extra augmented copies per training sample
EPOCHS = 200
BATCH_SIZE = 32
EARLY_STOP_PATIENCE = 20                  # stop after this many epochs without val improvement
LEARNING_RATE = 1e-3
DROPOUT = 0.3

# ---------------------------------------------------------------- fingerspelling (static images)
# A second, separate model for single-image hand shapes: ISL letters A-Z and
# digits 1-9 (src/train_letters.py). It does not replace the LSTM above.
# Each image becomes ONE 126-number vector, made by the same LandmarkExtractor.
LETTERS_IMAGES_DIR = RAW_DIR / "isl_letters"        # default; one sub-folder per letter
LETTERS_CACHE_DIR = ROOT_DIR / "data_letters"       # landmarks extracted from the images
# Malayalam letter image dataset (train_letters.py --language malayalam).
# 12,000 .jpg images, 60 folders x 200: 57 Malayalam letters (A, Aa, Ka, Kha,
# Zha, ...) plus Nothing, Space and R. Zip layout: image_data_2/<letter>/<n>.jpg,
# unzipped to raw/malayalam_letters/<letter>/<n>.jpg.
MALAYALAM_LETTERS_ZIP = Path(r"C:\Users\ashis\Downloads\image_data_2.zip")
MALAYALAM_LETTERS_DIR = RAW_DIR / "malayalam_letters"   # unzipped images (gitignored)
# Your OWN letter recordings from the Record page: data_letters_own/<letter>/<n>.npy,
# each (SEQ_LEN, NUM_FEATURES). The image dataset shows one person's hands only,
# so a few recordings of your own hands make the letters work for you.
OWN_LETTERS_DIR = ROOT_DIR / "data_letters_own"
LETTER_SIGN_PREFIX = "letter:"            # Record page value for a letter, e.g. "letter:C"
OWN_LETTERS_REPEAT = 3                    # own training frames count this many times
LETTERS_MODEL_PATH = MODELS_DIR / "isl_letters.keras"
LETTERS_LABELS_PATH = MODELS_DIR / "letters_labels.json"
# Malayalam model files: kept apart from the English ones, because both datasets
# have a letter called "A" and the caches/models would otherwise overwrite each other.
MALAYALAM_LETTERS_CACHE_DIR = ROOT_DIR / "data_letters_ml"
MALAYALAM_OWN_LETTERS_DIR = ROOT_DIR / "data_letters_own_ml"
MALAYALAM_LETTERS_MODEL_PATH = MODELS_DIR / "isl_letters_ml.keras"
MALAYALAM_LETTERS_LABELS_PATH = MODELS_DIR / "letters_ml_labels.json"
MALAYALAM_LETTERS_JSON = ROOT_DIR / "malayalam_letters.json"   # label -> Malayalam letter ("Ka" -> "ക")
MALAYALAM_LETTER_SIGN_PREFIX = "letter_ml:"   # Record page value for a Malayalam letter, e.g. "letter_ml:Ka"
# train_letters.py --language <name>: the default folders and file names for each language
LETTER_LANGUAGES = {
    "english": {"images_dir": LETTERS_IMAGES_DIR, "cache_dir": LETTERS_CACHE_DIR,
                "own_dir": OWN_LETTERS_DIR, "model_path": LETTERS_MODEL_PATH,
                "labels_path": LETTERS_LABELS_PATH, "report_prefix": "letters_"},
    "malayalam": {"images_dir": MALAYALAM_LETTERS_DIR, "cache_dir": MALAYALAM_LETTERS_CACHE_DIR,
                  "own_dir": MALAYALAM_OWN_LETTERS_DIR, "model_path": MALAYALAM_LETTERS_MODEL_PATH,
                  "labels_path": MALAYALAM_LETTERS_LABELS_PATH, "report_prefix": "letters_ml_"},
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
LETTERS_EPOCHS = 100
LETTERS_BATCH_SIZE = 128
LETTERS_AUGMENT_COPIES = 1                # extra augmented copies per training image

# Spelling live (src/speller.py, "Spell" mode of the website)
SPELL_THRESHOLD = 0.9                     # min probability to count a letter
LETTER_HOLD_SECONDS = 0.8                 # hold a letter this long to add it
WORD_GAP_SECONDS = 1.0                    # hands out of view this long = end of word
# Hands out of view at least this long = "hand lowered" (lets a letter be
# repeated). Shorter gaps are MediaPipe briefly losing the hand and are ignored,
# otherwise a held letter would be added twice.
RELEASE_SECONDS = 0.25
# Hand still in view but RELAXED (no letter above SPELL_THRESHOLD) at least this
# long = also "released", so a letter can be repeated without hiding the hand.
# Longer than RELEASE_SECONDS: a short confidence dip while holding a letter
# must not add it twice.
RELAX_SECONDS = 0.4

# ---------------------------------------------------------------- vocabulary
IDLE_LABEL = "nothing"                    # "no sign" class, never shown
SIGNS = [
    "hello", "thank_you", "yes", "no", "please", "sorry", "help",
    "water", "food", "doctor", "good", "name", "family", "where",
    IDLE_LABEL,
]

# ---------------------------------------------------------------- MediaPipe
# Hands: how sure MediaPipe must be before it STARTS tracking a new hand.
# 0.5 (the default) also "found" hands on the lips and face (a mouth can look
# like a palm). Measured on a 20 s webcam clip: 0.5 -> 15 fake hands,
# 0.65 -> 3, 0.7 -> 0, while every real hand at signing distance was kept.
# Once a real hand is found, tracking (below) follows it anywhere, also in
# front of the mouth, so signs made at the face still work.
MIN_HAND_DETECTION_CONFIDENCE = 0.7
MIN_DETECTION_CONFIDENCE = 0.5            # body pose (only used if USE_POSE is on)
MIN_TRACKING_CONFIDENCE = 0.5

# ---------------------------------------------------------------- real-time app
CONFIDENCE_THRESHOLD = 0.8                # min probability to accept a sign
STABLE_PREDICTIONS = 5                    # same sign must win this many times in a row
PREDICT_EVERY = 2                         # run the model every N frames (saves CPU)
MAX_SENTENCE_WORDS = 7                    # subtitle shows only the most recent words
CAMERA_INDEX = 0                          # default webcam
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ---------------------------------------------------------------- language model (src/llm.py)
# A local LLM turns the raw recognised words (English signs, or spelled
# English / Malayalam words) into one natural sentence in English AND
# Malayalam (fixes fingerspelling mistakes, ISL word order, adds "is/the/a").
# It runs in Ollama on this computer, so the project stays offline.
# Setup once:  ollama pull gemma4:e4b
# If Ollama is not running, the raw words are shown, exactly as before.
LLM_ENABLED = True
LLM_MODEL = "gemma4:e4b"                  # change here to try another model (e.g. "gemma4:e2b")
OLLAMA_URL = "http://127.0.0.1:11434"     # Ollama's default address (this computer only)
LLM_TIMEOUT_SECONDS = 120                 # first answer can be slow while the model loads
LLM_KEEP_ALIVE = "30m"                    # keep the model in memory between sentences
LLM_TEMPERATURE = 0.2                     # low = steady, predictable sentences
LLM_MAX_TOKENS = 200                      # one short sentence in both languages (Malayalam needs more tokens)
LLM_EXTRA_WORDS = 3                       # reject answers longer than 2 x words + this (made up)
LLM_CACHE_SIZE = 500                      # remembered sentences before the cache is emptied

# ---------------------------------------------------------------- website (src/web_server.py)
WEB_DIR = ROOT_DIR / "web"                # the SignBridge page: index.html, style.css, app.js
WEB_HOST = "127.0.0.1"                    # serve only to this computer (the page shows the webcam)
WEB_PORT = 8000                           # open http://localhost:8000
JPEG_QUALITY = 80                         # quality of the video frames sent to the page (0-100)
HISTORY_MAX = 200                         # signs kept in the session history

# Session recordings: Start Camera on the Translator page records the video
# (in the browser), Stop Camera saves it here with the translations made
# during it. Personal videos: the folder is never committed (see .gitignore).
RECORDINGS_DIR = ROOT_DIR / "recordings"
MAX_RECORDING_MB = 2000                   # refuse uploads bigger than this
THUMBNAIL_AFTER_SECONDS = 1.0             # the list picture = the frame after 1 s
