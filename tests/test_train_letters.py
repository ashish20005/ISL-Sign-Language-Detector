"""Tests for src/train_letters.py: image listing, mirroring, augmentation, model shape."""

import numpy as np
import pytest

import config
from src.train_letters import (augment_vector, augment_vectors, build_letters_model,
                               list_images, mirror_vector)


def _vector(left=True, right=True, seed=0):
    """A random 126-number vector with the chosen hands present."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=config.NUM_FEATURES).astype(np.float32)
    if not left:
        v[:config.HAND_FEATURES] = 0
    if not right:
        v[config.HAND_FEATURES:] = 0
    return v


def test_list_images_groups_by_folder_and_limits(tmp_path):
    for label in ("B", "A"):
        (tmp_path / label).mkdir()
        for i in range(3):
            (tmp_path / label / f"{i}.jpg").write_bytes(b"x")
    (tmp_path / "A" / "notes.txt").write_text("not an image")
    found = list_images(tmp_path, limit=2)
    assert list(found) == ["A", "B"]                 # alphabetical = class id order
    assert [f.name for f in found["A"]] == ["0.jpg", "1.jpg"]


def test_list_images_errors_on_empty_folder(tmp_path):
    with pytest.raises(ValueError):
        list_images(tmp_path)


def test_mirror_swaps_hands_and_negates_x():
    v = _vector(left=True, right=False)
    m = mirror_vector(v)
    assert not np.any(m[:config.HAND_FEATURES])                  # left slot now empty
    left_pts = v[:config.HAND_FEATURES].reshape(-1, 3)
    right_pts = m[config.HAND_FEATURES:].reshape(-1, 3)
    assert np.allclose(right_pts[:, 0], -left_pts[:, 0])
    assert np.allclose(right_pts[:, 1:], left_pts[:, 1:])


def test_mirror_twice_gives_original():
    v = _vector()
    assert np.allclose(mirror_vector(mirror_vector(v)), v)


def test_augment_keeps_missing_hand_zero():
    v = _vector(left=False, right=True)
    rng = np.random.default_rng(1)
    for _ in range(20):
        out = augment_vector(v, rng)
        assert out.shape == (config.NUM_FEATURES,)
        # exactly one hand slot is filled, the other is exactly zero
        filled = [np.any(out[:config.HAND_FEATURES]), np.any(out[config.HAND_FEATURES:])]
        assert sum(filled) == 1


def test_augment_vectors_counts():
    X = np.stack([_vector(seed=i) for i in range(5)])
    y = np.arange(5)
    X_aug, y_aug = augment_vectors(X, y, copies=2)
    assert X_aug.shape == (15, config.NUM_FEATURES)
    assert sorted(y_aug.tolist()) == sorted(np.tile(y, 3).tolist())


def test_letters_model_shape_and_probabilities():
    model = build_letters_model(num_classes=35)
    assert model.input_shape == (None, config.NUM_FEATURES)
    out = model.predict(np.zeros((3, config.NUM_FEATURES)), verbose=0)
    assert out.shape == (3, 35)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-5)
