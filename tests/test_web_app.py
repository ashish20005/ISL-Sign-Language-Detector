"""Tests for the webcam-free helpers in src/web_app.py (the Streamlit page)."""

import config
from src.web_app import load_model, status_text, subtitles_html


def test_status_while_collecting_frames():
    text, good = status_text(None, 0.0, 10)
    assert text == f"Collecting frames 10/{config.SEQ_LEN}" and not good


def test_status_waiting_when_idle():
    text, good = status_text(config.IDLE_LABEL, 0.99, config.SEQ_LEN)
    assert text == "Waiting for a sign..." and not good


def test_status_confident_sign_is_good():
    text, good = status_text("hello", 0.95, config.SEQ_LEN)
    assert text == "Sign: hello (95%)" and good


def test_status_unsure_sign_is_not_good():
    _, good = status_text("hello", config.CONFIDENCE_THRESHOLD - 0.1, config.SEQ_LEN)
    assert not good


def test_status_demo_mode():
    text, good = status_text("hello", 0.99, config.SEQ_LEN, demo=True)
    assert text.startswith("Demo mode") and not good


def test_subtitles_show_both_languages():
    out = subtitles_html("Thank you", "നന്ദി")
    assert "Thank you" in out and "നന്ദി" in out


def test_subtitles_placeholder_when_empty():
    assert "sentence will appear here" in subtitles_html("", "")


def test_subtitles_escape_html():
    out = subtitles_html("<b>hi</b>", "")
    assert "<b>" not in out and "&lt;b&gt;" in out


def test_load_model_without_model_gives_demo(tmp_path):
    model, labels = load_model(tmp_path)
    assert model is None and labels == list(config.SIGNS)
