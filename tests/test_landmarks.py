"""Tests for the pure-maths parts of src/landmarks.py (no webcam needed)."""

import numpy as np

import config
from src.landmarks import (LandmarkExtractor, build_feature_vector,
                           hand_coverage, normalise_hand)


def _fake_hand(seed=0):
    """A random but realistic-looking (21, 3) hand with a non-zero size."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.2, 0.8, size=(21, 3)).astype(np.float32)


def test_feature_vector_has_fixed_length():
    hand = _fake_hand()
    for left, right in [(hand, hand), (hand, None), (None, hand), (None, None)]:
        vec = build_feature_vector(left, right)
        assert vec.shape == (config.NUM_FEATURES,)
        assert vec.dtype == np.float32


def test_default_feature_count_is_126():
    assert config.NUM_FEATURES == 126


def test_missing_hand_is_zeros():
    vec = build_feature_vector(_fake_hand(), None)
    left = vec[:config.HAND_FEATURES]
    right = vec[config.HAND_FEATURES:2 * config.HAND_FEATURES]
    assert np.any(left)
    assert not np.any(right)


def test_no_hands_is_all_zeros():
    assert not np.any(build_feature_vector(None, None))


def test_wrist_becomes_origin():
    out = normalise_hand(_fake_hand())
    assert np.allclose(out[0], 0.0)


def test_hand_size_becomes_one():
    out = normalise_hand(_fake_hand())
    assert np.isclose(np.linalg.norm(out[9]), 1.0)


def test_position_invariance():
    """Moving the hand around the frame must not change the features."""
    hand = _fake_hand()
    moved = hand + np.array([0.3, -0.1, 0.05], dtype=np.float32)
    assert np.allclose(normalise_hand(hand), normalise_hand(moved), atol=1e-5)


def test_scale_invariance():
    """The hand closer to the camera (bigger) must give the same features."""
    hand = _fake_hand()
    wrist = hand[0]
    bigger = wrist + (hand - wrist) * 2.5
    assert np.allclose(normalise_hand(hand), normalise_hand(bigger), atol=1e-5)


def test_zero_hand_does_not_divide_by_zero():
    out = normalise_hand(np.zeros((21, 3)))
    assert not np.any(np.isnan(out))
    assert not np.any(out)


def test_hand_coverage():
    hand = _fake_hand()
    with_hand = build_feature_vector(hand, None)
    empty = build_feature_vector(None, None)
    assert hand_coverage(np.array([with_hand] * 3 + [empty])) == 0.75
    assert hand_coverage(np.array([empty] * 4)) == 0.0
    assert hand_coverage(np.zeros((0, config.NUM_FEATURES))) == 0.0


def test_hands_detected_count():
    hand = _fake_hand()
    assert LandmarkExtractor.hands_detected(build_feature_vector(None, None)) == 0
    assert LandmarkExtractor.hands_detected(build_feature_vector(hand, None)) == 1
    assert LandmarkExtractor.hands_detected(build_feature_vector(None, hand)) == 1
    assert LandmarkExtractor.hands_detected(build_feature_vector(hand, hand)) == 2


def test_hand_detection_is_strict_enough_to_ignore_lips():
    # 0.5 detected the lips/face as a hand on a real webcam clip; 0.7 removed
    # every fake hand and kept the real ones (see config.py). Don't lower it.
    import config
    assert config.MIN_HAND_DETECTION_CONFIDENCE >= 0.7
