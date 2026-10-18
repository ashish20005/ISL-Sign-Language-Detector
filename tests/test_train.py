"""Tests for src/train.py: model shape and per-source accuracy (no full training)."""

import numpy as np

import config
from src.train import accuracy_by_source, build_model


def test_model_input_and_output_shape():
    model = build_model(num_classes=5)
    assert model.input_shape == (None, config.SEQ_LEN, config.NUM_FEATURES)
    assert model.output_shape == (None, 5)


def test_model_outputs_probabilities():
    model = build_model(num_classes=4)
    out = model.predict(np.zeros((2, config.SEQ_LEN, config.NUM_FEATURES)), verbose=0)
    assert out.shape == (2, 4)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-5)


def test_accuracy_by_source_splits_own_and_include():
    paths = ["d/a/0.npy", "d/a/1.npy", "d/a/include_0.npy", "d/a/include_1.npy"]
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 1, 0]
    scores = accuracy_by_source(y_true, y_pred, paths)
    assert scores["all"] == (0.75, 4)
    assert scores["own"] == (1.0, 2)
    assert scores["include"] == (0.5, 2)


def test_accuracy_by_source_without_include():
    scores = accuracy_by_source([0, 1], [0, 1], ["d/a/0.npy", "d/b/1.npy"])
    assert "include" not in scores
    assert scores["own"] == (1.0, 2)
