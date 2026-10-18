"""Tests for src/preprocess.py (loading, splitting, augmentation)."""

import numpy as np
import pytest

import config
from src.preprocess import (augment_dataset, augment_sequence, discover_labels,
                            load_dataset, load_files, source_of, split_dataset)

SHAPE = (config.SEQ_LEN, config.NUM_FEATURES)


def make_sample(rng, right_hand=True):
    """Random sample; optionally with the right hand missing (zeros)."""
    seq = rng.normal(0, 0.5, size=SHAPE).astype(np.float32)
    if not right_hand:
        seq[:, config.HAND_FEATURES:2 * config.HAND_FEATURES] = 0
    return seq


@pytest.fixture
def data_dir(tmp_path):
    """A small fake data/ folder: 3 signs x 20 samples (2 of them 'INCLUDE')."""
    rng = np.random.default_rng(0)
    for sign in ["hello", "nothing", "water"]:
        d = tmp_path / sign
        d.mkdir()
        for i in range(18):
            np.save(d / f"{i}.npy", make_sample(rng))
        for i in range(2):
            np.save(d / f"include_{i}.npy", make_sample(rng))
    return tmp_path


def test_source_of():
    assert source_of("data/hello/3.npy") == config.SOURCE_OWN
    assert source_of("data/hello/include_3.npy") == config.SOURCE_INCLUDE


def test_discover_labels_sorted_and_non_empty_only(data_dir):
    (data_dir / "empty_sign").mkdir()
    assert discover_labels(data_dir) == ["hello", "nothing", "water"]


def test_load_dataset_shapes(data_dir):
    X, y, labels, paths = load_dataset(data_dir)
    assert X.shape == (60,) + SHAPE
    assert y.shape == (60,)
    assert labels == ["hello", "nothing", "water"]
    assert len(paths) == 60
    assert set(np.bincount(y)) == {20}


def test_load_dataset_rejects_wrong_shape(data_dir):
    np.save(data_dir / "hello" / "99.npy", np.zeros((10, 5)))
    with pytest.raises(ValueError, match="expected"):
        load_dataset(data_dir)


def test_load_dataset_empty_folder(tmp_path):
    with pytest.raises(ValueError, match="No .npy"):
        load_dataset(tmp_path)


def test_split_is_stratified_and_disjoint(data_dir):
    X, y, labels, paths = load_dataset(data_dir)
    parts = split_dataset(X, y, paths)
    sizes = {k: len(v[1]) for k, v in parts.items()}
    assert sum(sizes.values()) == 60
    assert sizes["test"] == 9 and sizes["val"] == 9          # 15% of 60
    for _, part_y, _ in parts.values():                      # every sign in every part
        assert set(part_y) == {0, 1, 2}
    all_paths = [p for v in parts.values() for p in v[2]]
    assert len(set(all_paths)) == 60                         # no sample used twice


def test_split_is_repeatable(data_dir):
    X, y, _, paths = load_dataset(data_dir)
    assert split_dataset(X, y, paths)["test"][2] == split_dataset(X, y, paths)["test"][2]


def test_split_needs_enough_samples():
    X = np.zeros((6,) + SHAPE)
    y = np.array([0, 0, 0, 1, 1, 1])
    with pytest.raises(ValueError, match="at least 7"):
        split_dataset(X, y, [str(i) for i in range(6)])


def test_load_files_matches_labels(data_dir):
    paths = [str(data_dir / "water" / "0.npy"), str(data_dir / "hello" / "1.npy")]
    X, y = load_files(paths, ["hello", "nothing", "water"])
    assert X.shape == (2,) + SHAPE
    assert list(y) == [2, 0]


def test_augment_keeps_shape_and_changes_values():
    rng = np.random.default_rng(1)
    seq = make_sample(rng)
    out = augment_sequence(seq, np.random.default_rng(2))
    assert out.shape == SHAPE and out.dtype == np.float32
    assert not np.allclose(out, seq)


def test_augment_keeps_missing_hand_zero():
    seq = make_sample(np.random.default_rng(1), right_hand=False)
    out = augment_sequence(seq, np.random.default_rng(3))
    assert not np.any(out[:, config.HAND_FEATURES:2 * config.HAND_FEATURES])


def test_augment_dataset_size_and_labels():
    rng = np.random.default_rng(0)
    X = np.array([make_sample(rng) for _ in range(10)])
    y = np.arange(10) % 2
    X_aug, y_aug = augment_dataset(X, y, copies=2)
    assert X_aug.shape == (30,) + SHAPE
    assert np.bincount(y_aug).tolist() == [15, 15]


def test_augment_dataset_zero_copies_keeps_originals():
    rng = np.random.default_rng(0)
    X = np.array([make_sample(rng) for _ in range(4)])
    X_aug, _ = augment_dataset(X, np.zeros(4, dtype=int), copies=0)
    assert len(X_aug) == 4
