"""Tests for the pure helpers in src/extract_from_videos.py (no videos needed)."""

import numpy as np
import pytest

import config
from src.extract_from_videos import (find_word_folders, next_include_index,
                                     normalise_name, parse_mapping,
                                     resample_sequence, trim_idle)

H = config.HAND_FEATURES
F = config.NUM_FEATURES


def seq_with_left_hand(values):
    """Sequence where the left hand's numbers in frame t all equal values[t] (0 = missing)."""
    seq = np.zeros((len(values), F), dtype=np.float32)
    for t, v in enumerate(values):
        seq[t, :H] = v
    return seq


@pytest.mark.parametrize("raw, expected", [
    ("12. Thank you", "thank_you"),
    ("1. loud", "loud"),
    ("Good Morning", "good_morning"),
    ("water", "water"),
    ("  3) Hello! ", "hello"),
])
def test_normalise_name(raw, expected):
    assert normalise_name(raw) == expected


def test_parse_mapping():
    assert parse_mapping(["Thank You=thank_you", "hi=hello"]) == {"thank_you": "thank_you",
                                                                 "hi": "hello"}
    assert parse_mapping(None) == {}
    with pytest.raises(ValueError):
        parse_mapping(["no-equals-sign"])


def test_find_word_folders(tmp_path):
    (tmp_path / "Greetings" / "1. Hello").mkdir(parents=True)
    (tmp_path / "Greetings" / "1. Hello" / "a.MOV").write_bytes(b"")
    (tmp_path / "Greetings" / "1. Hello" / "notes.txt").write_text("x")
    (tmp_path / "Other" / "Hello").mkdir(parents=True)
    (tmp_path / "Other" / "Hello" / "b.mp4").write_bytes(b"")
    found = find_word_folders(tmp_path)
    assert list(found) == ["hello"]
    assert len(found["hello"]) == 2            # merged across categories, .txt ignored


def test_resample_to_exact_length():
    for T in [1, 10, 30, 95]:
        out = resample_sequence(np.random.rand(T, F), 30)
        assert out.shape == (30, F)


def test_resample_same_length_is_unchanged():
    seq = np.random.rand(30, F).astype(np.float32)
    assert np.allclose(resample_sequence(seq, 30), seq)


def test_resample_interpolates_between_present_hands():
    out = resample_sequence(seq_with_left_hand([1.0, 3.0]), 3)
    assert np.allclose(out[:, 0], [1.0, 2.0, 3.0])     # middle frame is blended


def test_resample_never_blends_with_missing_hand():
    out = resample_sequence(seq_with_left_hand([1.0, 0.0]), 5)
    # every value is either the real hand (1.0) or missing (0.0), never 0.5 etc.
    assert set(np.unique(out[:, 0])) <= {0.0, 1.0}


def test_trim_idle_removes_empty_start_and_end():
    seq = seq_with_left_hand([0, 0, 1, 2, 0, 3, 0])
    out = trim_idle(seq)
    assert out[:, 0].tolist() == [1, 2, 0, 3]          # gap in the middle is kept


def test_trim_idle_all_empty_unchanged():
    seq = np.zeros((5, F))
    assert trim_idle(seq).shape == (5, F)


def test_next_include_index(tmp_path):
    assert next_include_index(tmp_path) == 0
    for name in ["include_0.npy", "include_4.npy", "7.npy"]:
        np.save(tmp_path / name, np.zeros(1))
    assert next_include_index(tmp_path) == 5          # own recording 7.npy ignored
