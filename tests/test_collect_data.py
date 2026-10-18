"""Tests for the non-webcam parts of src/collect_data.py."""

import numpy as np

import config
from src.collect_data import next_sample_index, parse_args


def test_next_index_empty_or_missing_folder(tmp_path):
    assert next_sample_index(tmp_path / "does_not_exist") == 0
    assert next_sample_index(tmp_path) == 0


def test_next_index_continues_numbering(tmp_path):
    for name in ["0.npy", "1.npy", "5.npy"]:
        np.save(tmp_path / name, np.zeros(1))
    assert next_sample_index(tmp_path) == 6             # never overwrites


def test_next_index_ignores_include_files(tmp_path):
    np.save(tmp_path / "include_9.npy", np.zeros(1))
    np.save(tmp_path / "2.npy", np.zeros(1))
    assert next_sample_index(tmp_path) == 3


def test_parse_args_defaults():
    args = parse_args([])
    assert args.signs == config.SIGNS
    assert args.sequences == config.DEFAULT_NUM_SEQUENCES
    assert args.seq_len == config.SEQ_LEN


def test_parse_args_custom():
    args = parse_args(["--signs", "hello", "water", "--sequences", "10"])
    assert args.signs == ["hello", "water"]
    assert args.sequences == 10
