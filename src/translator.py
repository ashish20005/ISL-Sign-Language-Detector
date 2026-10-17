"""
Mapping stage: turn a recognised sign label into English and Malayalam text.

Pipeline position:  Capture -> Landmarks -> Recognition -> [Mapping] -> Display

The model only knows labels like "thank_you". This module looks them up in
signs.json, which we write and check ourselves:

    "thank_you": {"en": "Thank you", "ml": "നന്ദി"}
"""

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


class MissingSignError(KeyError):
    """Raised when a label the model can predict has no entry in signs.json."""


class Translator:
    """Looks up the English and Malayalam text for each sign label."""

    def __init__(self, json_path=config.SIGNS_JSON):
        """
        Load the label -> text mapping.

        Args:
            json_path: path to signs.json (str or Path).
        Raises:
            ValueError if an entry is missing its "en" or "ml" field.
        """
        with open(json_path, encoding="utf-8") as f:
            self.mapping = json.load(f)
        for label, entry in self.mapping.items():
            if "en" not in entry or "ml" not in entry:
                raise ValueError(
                    f"signs.json entry '{label}' must have both 'en' and 'ml'.")

    def translate(self, label):
        """
        Get the two translations of one sign.

        Args:
            label: sign label string, e.g. "thank_you".
        Returns:
            (english, malayalam) tuple of strings, e.g. ("Thank you", "നന്ദി").
        Raises:
            MissingSignError if the label is not in signs.json.
        """
        if label not in self.mapping:
            raise MissingSignError(
                f"Sign '{label}' is not in signs.json. Add an entry like "
                f'"{label}": {{"en": "...", "ml": "..."}}')
        entry = self.mapping[label]
        return entry["en"], entry["ml"]

    def check_labels(self, labels):
        """
        Make sure every label the model was trained on has a translation.
        Call this once at start-up so a missing entry fails early and clearly.

        Args:
            labels: iterable of label strings (e.g. from models/labels.json).
        Raises:
            MissingSignError listing all missing labels.
        """
        missing = [label for label in labels if label not in self.mapping]
        if missing:
            raise MissingSignError(
                f"These trained signs are missing from signs.json: {missing}")
