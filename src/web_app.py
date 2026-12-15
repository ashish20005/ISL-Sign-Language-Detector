"""
Web version of the real-time ISL translator, built with Streamlit.

Same pipeline as src/app.py (Capture -> Landmarks -> LSTM -> smoothing ->
signs.json), but the output is shown in a browser page instead of an OpenCV
window. Everything still runs on this computer: Streamlit starts a local web
server, the webcam is read here with OpenCV, and the page only displays the
result. No internet connection is needed.

Because the browser shows Malayalam text natively, the subtitles are plain
HTML here (no Pillow rendering needed); the video only gets the hand skeleton.

Run (from the isl-translator folder):
    .venv\\Scripts\\streamlit run src\\web_app.py
Then open http://localhost:8501 if the browser doesn't open by itself.
"""

import html
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.app import DEMO_WORDS, FpsCounter, PredictionSmoother, SentenceBuffer  # noqa: E402


# ======================================================================
# Small helpers that don't need Streamlit or a webcam (unit-tested in
# tests/test_web_app.py)
# ======================================================================

def status_text(current, confidence, window_fill, demo=False):
    """
    The one-line status shown above the subtitles.

    Args:
        current: label currently predicted (str or None).
        confidence: its probability (float 0-1).
        window_fill: how many of the SEQ_LEN frames are collected so far.
        demo: True when running without a model.
    Returns:
        (text, is_good) — is_good is True when a real sign is confidently seen.
    """
    if demo:
        return "Demo mode: no model loaded, use the word buttons to add words", False
    if window_fill < config.SEQ_LEN:
        return f"Collecting frames {window_fill}/{config.SEQ_LEN}", False
    if current is None or current == config.IDLE_LABEL:
        return "Waiting for a sign...", False
    good = confidence >= config.CONFIDENCE_THRESHOLD
    return f"Sign: {current} ({confidence * 100:.0f}%)", good


def subtitles_html(english, malayalam):
    """
    HTML for the two subtitle lines (English and Malayalam).

    Args:
        english: English sentence (str).
        malayalam: Malayalam sentence (str).
    Returns:
        HTML string; the text is escaped so it can't break the page.
    """
    en = html.escape(english) if english else '<span class="muted">(sentence will appear here)</span>'
    ml = html.escape(malayalam)
    return (f'<div class="subs"><div class="en">{en}</div>'
            f'<div class="ml" lang="ml">{ml or "&nbsp;"}</div></div>')


def load_model(models_dir=config.MODELS_DIR):
    """
    Load the trained LSTM and its label order, if they exist.

    Args:
        models_dir: folder holding the model and labels.json.
    Returns:
        (model, labels), or (None, config.SIGNS) when there is no trained model
        (the page then runs in demo mode).
    """
    model_path = Path(models_dir) / config.MODEL_PATH.name
    labels_path = Path(models_dir) / config.LABELS_PATH.name
    if not (model_path.exists() and labels_path.exists()):
        return None, list(config.SIGNS)
    import keras
    model = keras.models.load_model(model_path)
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    return model, labels


# ======================================================================
# The Streamlit page
# ======================================================================

PAGE_CSS = """
<style>
.subs {background:#111; border-radius:10px; padding:14px 18px; margin-top:6px;}
.subs .en {color:#fff; font-size:1.7rem; line-height:1.3; min-height:2.2rem;}
.subs .ml {color:#ffd54a; font-size:1.7rem; line-height:1.5; min-height:2.5rem;
           font-family:'Noto Sans Malayalam','Nirmala UI',sans-serif;}
.subs .muted {color:#888; font-size:1.1rem;}
.status {font-size:1.15rem; padding:8px 12px; border-radius:8px; background:#f1f3f5; color:#222;}
.status.good {background:#d3f9d8; color:#2b8a3e; font-weight:600;}
</style>
"""


def main():
    """Build the page and, while 'Start camera' is on, run the live loop."""
    import cv2
    import streamlit as st

    from src.landmarks import LandmarkExtractor
    from src.speech import Speaker
    from src.translator import Translator

    st.set_page_config(page_title="ISL Translator", layout="wide")
    st.markdown(PAGE_CSS, unsafe_allow_html=True)

    # --- things loaded once and shared by every rerun of this script
    @st.cache_resource
    def get_translator():
        return Translator()

    @st.cache_resource
    def get_model():
        return load_model()

    @st.cache_resource
    def get_speaker():
        return Speaker()

    translator = get_translator()
    model, labels = get_model()
    speaker = get_speaker()
    translator.check_labels(labels)
    demo = model is None

    # --- per-browser-tab state that survives button clicks
    ss = st.session_state
    if "sentence" not in ss:
        ss.sentence = SentenceBuffer()
        if demo:
            for word in DEMO_WORDS[:2]:            # start with a sample sentence
                ss.sentence.add(*translator.translate(word))

    # --- sidebar controls
    with st.sidebar:
        st.header("Controls")
        running = st.toggle("Start camera", value=False)
        camera = st.number_input("Camera index", 0, 5, config.CAMERA_INDEX)
        threshold = st.slider("Confidence threshold", 0.5, 0.99,
                              config.CONFIDENCE_THRESHOLD, 0.01, disabled=demo)
        stable = st.slider("Stable predictions", 1, 15,
                           config.STABLE_PREDICTIONS, disabled=demo)
        c1, c2 = st.columns(2)
        if c1.button("Clear", width="stretch"):
            ss.sentence.clear()
            ss.pop("smoother", None)
        if c2.button("Speak", width="stretch", disabled=not speaker.enabled):
            speaker.say(*ss.sentence.lines())
        if not speaker.enabled:
            st.caption("Text-to-speech is unavailable on this computer.")
        if demo:
            st.subheader("Add a sample word")
            for word in DEMO_WORDS:
                if st.button(translator.translate(word)[0], key=f"demo_{word}",
                             width="stretch"):
                    ss.sentence.add(*translator.translate(word))

    # rebuild the smoother whenever its settings change
    if ss.get("smoother_cfg") != (threshold, stable):
        ss.smoother = PredictionSmoother(labels, threshold=threshold, stable=stable)
        ss.smoother_cfg = (threshold, stable)
    if "smoother" not in ss:
        ss.smoother = PredictionSmoother(labels, threshold=threshold, stable=stable)

    # --- page layout
    st.title("ISL → English + Malayalam")
    if demo:
        st.info(f"No trained model found in `{config.MODELS_DIR.name}/`, so this is a "
                "demo: the camera and hand skeleton work, but signs are not recognised. "
                "Run `src/train.py` to train the model.")
    video_col, text_col = st.columns([3, 2])
    with video_col:
        video_slot = st.empty()
        fps_slot = st.empty()
    with text_col:
        status_slot = st.empty()
        subs_slot = st.empty()

    def show_text(current, confidence, window_fill):
        """Refresh the status line and the subtitles."""
        text, good = status_text(current, confidence, window_fill, demo)
        status_slot.markdown(f'<div class="status{" good" if good else ""}">'
                             f"{html.escape(text)}</div>", unsafe_allow_html=True)
        subs_slot.markdown(subtitles_html(*ss.sentence.lines()), unsafe_allow_html=True)

    show_text(None, 0.0, 0)
    if not running:
        video_slot.info("Camera is off. Turn on **Start camera** in the sidebar.")
        return

    # --- live loop: runs until the toggle is switched off (Streamlit then
    # reruns the script, which stops this loop; `finally` frees the webcam)
    cap = cv2.VideoCapture(int(camera))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    if not cap.isOpened():
        video_slot.error("Could not open the webcam. Is another app (or the desktop "
                         "app) using it? Try another camera index.")
        return

    window = deque(maxlen=config.SEQ_LEN)       # sliding window of the last 30 frames
    smoother = ss.smoother
    current, confidence = None, 0.0
    fps = FpsCounter()
    frame_no = 0
    try:
        with LandmarkExtractor() as extractor:
            while True:
                ok, frame = cap.read()
                if not ok:
                    video_slot.error("Lost the webcam feed.")
                    break
                frame = cv2.flip(frame, 1)                  # mirror view
                features, results = extractor.process(frame)
                extractor.draw(frame, results)
                window.append(features)
                frame_no += 1

                changed = False
                if (model is not None and len(window) == config.SEQ_LEN
                        and frame_no % config.PREDICT_EVERY == 0):
                    batch = np.array(window, dtype=np.float32)[np.newaxis]
                    probs = model.predict_on_batch(batch)[0]   # fast; see CLAUDE notes
                    accepted, current, confidence = smoother.update(probs)
                    if accepted:
                        ss.sentence.add(*translator.translate(accepted))
                    changed = True

                video_slot.image(frame, channels="BGR", width="stretch")
                # text updates are slower than images, so do them only when needed
                if changed or frame_no <= config.SEQ_LEN or frame_no % 10 == 0:
                    show_text(current, confidence, len(window))
                if frame_no % 10 == 0:
                    fps_slot.caption(f"FPS {fps.tick():.1f}")
                else:
                    fps.tick()
                time.sleep(0.001)                           # let Streamlit breathe
    finally:
        cap.release()


if __name__ == "__main__":
    main()
