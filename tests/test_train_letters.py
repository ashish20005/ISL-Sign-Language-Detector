"""Tests for src/train_letters.py: image listing, mirroring, augmentation, model shape."""

import numpy as np
import pytest

import config
from src.train_letters import (augment_vector, augment_vectors, build_letters_model,
                               drop_empty_labels,
                               list_images, load_cache, load_own_letters, mirror_vector,
                               parse_args, write_metrics)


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


def test_load_cache_reads_saved_landmarks_in_label_order(tmp_path):
    for label, n, skipped in [("B", 2, 1), ("A", 3, 0), ("Nothing", 0, 5)]:
        np.savez_compressed(tmp_path / f"{label}.npz",
                            features=np.ones((n, config.NUM_FEATURES), np.float32),
                            names=np.array([f"{i}.jpg" for i in range(n)]),
                            skipped=skipped, source="x", num_images=n + skipped)
    X, y, labels, names, skipped = load_cache(tmp_path)
    assert labels == ["A", "B", "Nothing"]               # same order as the image folders
    assert X.shape == (5, config.NUM_FEATURES) and list(y) == [0, 0, 0, 1, 1]
    assert names[0] == "A/0.jpg" and skipped == 6


def test_load_cache_errors_without_files(tmp_path):
    with pytest.raises(ValueError):
        load_cache(tmp_path)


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


def test_load_own_letters_splits_whole_recordings(tmp_path):
    seq = np.ones((config.SEQ_LEN, config.NUM_FEATURES), dtype=np.float32)
    seq[0] = 0                                     # one frame without a hand: dropped
    (tmp_path / "C").mkdir()
    for n in range(10):
        np.save(tmp_path / "C" / f"{n}.npy", seq * (n + 1))
    (tmp_path / "Q").mkdir()
    np.save(tmp_path / "Q" / "0.npy", seq)         # fewer than 5 files: all train
    (tmp_path / "junk").mkdir()                    # not a label: ignored
    np.save(tmp_path / "junk" / "0.npy", seq)

    own = load_own_letters(tmp_path, ["A", "C", "Q"])
    per = config.SEQ_LEN - 1
    X, y, names = own["train"]
    assert X.shape == (7 * per, 2 * config.HAND_FEATURES)
    assert sorted(set(y.tolist())) == [1, 2]
    assert len(own["val"][1]) == 2 * per and len(own["test"][1]) == 2 * per
    test_files = {n.split("#")[0] for n in own["test"][2]}
    assert test_files == {"own/C/4.npy", "own/C/9.npy"}
    train_files = {n.split("#")[0] for n in names}
    assert not test_files & train_files            # a recording is never in both


def test_load_own_letters_without_folder(tmp_path):
    own = load_own_letters(tmp_path / "missing", ["A"])
    assert all(len(own[p][1]) == 0 for p in ("train", "val", "test"))


def test_parse_args_english_defaults():
    args = parse_args([])
    assert args.language == "english"
    assert args.images_dir == config.LETTERS_IMAGES_DIR
    assert args.cache_dir == config.LETTERS_CACHE_DIR
    assert args.own_dir == config.OWN_LETTERS_DIR
    assert args.model_name == "isl_letters.keras"
    assert args.labels_name == "letters_labels.json"
    assert args.report_prefix == "letters_"


def test_parse_args_malayalam_uses_separate_files():
    args = parse_args(["--language", "malayalam"])
    assert args.images_dir == config.MALAYALAM_LETTERS_DIR
    assert args.cache_dir == config.MALAYALAM_LETTERS_CACHE_DIR
    assert args.own_dir == config.MALAYALAM_OWN_LETTERS_DIR
    assert args.model_name == "isl_letters_ml.keras"
    assert args.labels_name == "letters_ml_labels.json"
    assert args.report_prefix == "letters_ml_"
    english = parse_args([])
    # nothing may be shared, or one language would overwrite the other
    for name in ("cache_dir", "own_dir", "model_name", "labels_name", "report_prefix"):
        assert getattr(args, name) != getattr(english, name)


def test_parse_args_explicit_dir_beats_language_default(tmp_path):
    args = parse_args(["--language", "malayalam", "--images-dir", str(tmp_path)])
    assert args.images_dir == tmp_path
    assert args.cache_dir == config.MALAYALAM_LETTERS_CACHE_DIR


def test_write_metrics_malayalam_title(tmp_path):
    y = np.array([0, 1, 1])
    path = tmp_path / "m.md"
    accuracy = write_metrics(path, ["Ka", "Kha"], y, y, 0, 3, language="malayalam")
    assert accuracy == 1.0
    assert path.read_text(encoding="utf-8").startswith(
        "# Fingerspelling model, Malayalam letters - test results")


def test_drop_empty_labels_renumbers():
    X = np.zeros((3, 126), dtype=np.float32)
    y = np.array([0, 2, 2])
    X2, y2, labels, names, dropped = drop_empty_labels(X, y, ["A", "Nothing", "Ka"], ["a", "b", "c"])
    assert dropped == ["Nothing"]
    assert labels == ["A", "Ka"]
    assert y2.tolist() == [0, 1, 1]
    assert X2 is X and names == ["a", "b", "c"]


def test_drop_empty_labels_nothing_to_drop():
    y = np.array([0, 1])
    _, y2, labels, _, dropped = drop_empty_labels(np.zeros((2, 126)), y, ["A", "B"], ["a", "b"])
    assert dropped == [] and labels == ["A", "B"] and y2 is y
