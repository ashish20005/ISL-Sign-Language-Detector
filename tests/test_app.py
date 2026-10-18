"""Tests for the prediction smoothing and sentence logic in src/app.py."""

import numpy as np

from src.app import FpsCounter, PredictionSmoother, SentenceBuffer

LABELS = ["hello", "nothing", "water"]


def probs(label, confidence=0.95):
    """Fake model output where `label` wins with the given confidence."""
    p = np.full(len(LABELS), (1 - confidence) / (len(LABELS) - 1))
    p[LABELS.index(label)] = confidence
    return p


def feed(smoother, label, times, confidence=0.95):
    """Feed the same prediction several times; return the accepted labels."""
    return [a for a in (smoother.update(probs(label, confidence))[0] for _ in range(times)) if a]


def make():
    return PredictionSmoother(LABELS, threshold=0.8, stable=3, idle_label="nothing")


def test_sign_accepted_after_stable_predictions():
    s = make()
    assert s.update(probs("hello"))[0] is None
    assert s.update(probs("hello"))[0] is None
    assert s.update(probs("hello"))[0] == "hello"      # 3rd in a row


def test_low_confidence_is_ignored():
    assert feed(make(), "hello", 10, confidence=0.5) == []


def test_flicker_resets_streak():
    s = make()
    feed(s, "hello", 2)
    feed(s, "water", 1)                                # interrupts the streak
    assert feed(s, "hello", 2) == []                   # needs 3 fresh wins
    assert feed(s, "hello", 1) == ["hello"]


def test_low_confidence_frame_resets_streak():
    s = make()
    feed(s, "hello", 2)
    feed(s, "hello", 1, confidence=0.4)
    assert feed(s, "hello", 2) == []


def test_idle_class_is_never_emitted():
    assert feed(make(), "nothing", 20) == []


def test_no_back_to_back_repeats():
    s = make()
    assert feed(s, "hello", 20) == ["hello"]           # held for long: only once


def test_repeat_allowed_after_idle():
    s = make()
    feed(s, "hello", 3)
    feed(s, "nothing", 3)                              # hands down
    assert feed(s, "hello", 3) == ["hello"]


def test_different_sign_can_follow_directly():
    s = make()
    feed(s, "hello", 3)
    assert feed(s, "water", 3) == ["water"]


def test_update_reports_current_label_and_confidence():
    _, label, conf = make().update(probs("water", 0.9))
    assert label == "water"
    assert abs(conf - 0.9) < 1e-6


def test_reset_forgets_last_word():
    s = make()
    feed(s, "hello", 3)
    s.reset()
    assert feed(s, "hello", 3) == ["hello"]


def test_sentence_buffer_both_languages():
    b = SentenceBuffer(max_words=10)
    b.add("Hello", "നമസ്കാരം")
    b.add("Water", "വെള്ളം")
    assert b.lines() == ("Hello Water", "നമസ്കാരം വെള്ളം")


def test_sentence_buffer_shows_only_recent_words():
    b = SentenceBuffer(max_words=2)
    for w in ["a", "b", "c"]:
        b.add(w, w)
    assert b.lines() == ("b c", "b c")


def test_sentence_buffer_clear():
    b = SentenceBuffer()
    b.add("Hello", "നമസ്കാരം")
    b.clear()
    assert b.lines() == ("", "")


def test_fps_counter_counts_frames():
    f = FpsCounter()
    for _ in range(5):
        assert f.tick() > 0
    assert f.frames == 5
    assert f.average() > 0
