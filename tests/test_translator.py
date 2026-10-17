"""Tests for src/translator.py."""

import json

import pytest

import config
from src.translator import MissingSignError, Translator


def test_known_sign_returns_both_languages():
    en, ml = Translator().translate("thank_you")
    assert en == "Thank you"
    assert ml == "നന്ദി"


def test_unknown_sign_raises_clear_error():
    with pytest.raises(MissingSignError, match="not in signs.json"):
        Translator().translate("does_not_exist")


def test_every_configured_sign_has_a_translation():
    """Every sign in config.SIGNS must be in signs.json."""
    Translator().check_labels(config.SIGNS)


def test_check_labels_lists_missing():
    with pytest.raises(MissingSignError, match="banana"):
        Translator().check_labels(["hello", "banana"])


def test_entry_without_malayalam_is_rejected(tmp_path):
    bad = tmp_path / "signs.json"
    bad.write_text(json.dumps({"hello": {"en": "Hello"}}), encoding="utf-8")
    with pytest.raises(ValueError):
        Translator(bad)


def test_real_signs_have_non_empty_text():
    """All signs except the idle class must have visible text."""
    tr = Translator()
    for label in config.SIGNS:
        en, ml = tr.translate(label)
        if label == config.IDLE_LABEL:
            continue
        assert en.strip() and ml.strip(), label
