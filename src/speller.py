"""
Spelling: turn a stream of single-frame letter predictions into words.

Used by the website's "Spell" mode together with the fingerspelling model
from src/train_letters.py (letters A-Z, digits 1-9).

The rules (simple enough to explain with a webcam in front of you):
  * HOLD a letter steady for LETTER_HOLD_SECONDS -> it is added to the word.
  * A letter is added ONCE. To add the same letter again (the "LL" in HELLO),
    lower your hand / take it out of view for a moment (at least
    RELEASE_SECONDS), then sign it again. Shorter gaps are MediaPipe briefly
    losing the hand and are ignored, so a held letter is never doubled.
  * Keep your hands out of view for WORD_GAP_SECONDS -> the word is finished
    and the next letters start a new word.
  * Buttons on the page can also add a space, delete a letter, or clear.

Times are passed in (`now`) instead of read from the clock, so the logic can
be unit-tested without waiting (tests/test_speller.py).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


class Speller:
    """Keeps the spelled words and decides when a letter is accepted."""

    def __init__(self, labels, threshold=config.SPELL_THRESHOLD,
                 hold_seconds=config.LETTER_HOLD_SECONDS,
                 word_gap_seconds=config.WORD_GAP_SECONDS,
                 release_seconds=config.RELEASE_SECONDS):
        """
        Args:
            labels: letter labels in model-output order (models/letters_labels.json).
            threshold: minimum probability for a letter to count.
            hold_seconds: how long a letter must be held to be added.
            word_gap_seconds: how long without hands ends a word.
            release_seconds: how long without hands counts as "hand lowered".
        """
        self.labels = list(labels)
        self.threshold = threshold
        self.hold_seconds = hold_seconds
        self.word_gap_seconds = word_gap_seconds
        self.release_seconds = release_seconds
        self.reset()

    def reset(self):
        """Forget all text and the letter being held."""
        self.words = []            # finished words, e.g. ["HELLO"]
        self.current = ""          # the word being spelled, e.g. "WOR"
        # Confidence of each added letter, to give every word a confidence
        # (its LEAST sure letter). Kept in step with `words` and `current`.
        self.words_conf = []       # one number per finished word
        self.current_conf = []     # one number per letter of `current`
        self.last_word_confidence = 0.0   # confidence of the word finished last
        self._reset_hold()
        self.last_added = None     # letter just added (not added again while held)
        self.no_hand_since = None  # when the hands left the view

    def _reset_hold(self):
        """No letter is being held right now."""
        self.candidate = None      # letter currently held
        self.since = None          # when the hold started
        self.letter = None         # top letter for the display
        self.confidence = 0.0
        self.progress = 0.0        # 0..1: how far the hold is (for the progress bar)

    def update(self, probabilities, now):
        """
        Feed one camera frame.

        Args:
            probabilities: (num_letters,) model output, or None when no hand is seen.
            now: time of the frame in seconds (e.g. time.perf_counter()).
        Returns:
            the finished word (str) if a word was just completed, else None.
        """
        if probabilities is None:
            return self._no_hand(now)
        self.no_hand_since = None

        best = int(np.argmax(probabilities))
        self.letter, self.confidence = self.labels[best], float(probabilities[best])
        if self.confidence < self.threshold:
            self.candidate, self.since, self.progress = None, None, 0.0
            return None

        if self.letter != self.candidate:          # a new letter: start timing it
            self.candidate, self.since = self.letter, now
        # Already added and not yet "released" (hand out of view, or another
        # letter added): a one-frame flicker to another letter must not let
        # the held letter be added twice.
        if self.letter == self.last_added:
            self.progress = 1.0
            return None

        self.progress = min(1.0, (now - self.since) / self.hold_seconds)
        if self.progress >= 1.0:
            self.current += self.letter
            self.current_conf.append(self.confidence)
            self.last_added = self.letter
        return None

    def _no_hand(self, now):
        """
        No hand in this frame. A very short gap (MediaPipe lost the hand for a
        frame or two) changes nothing. After RELEASE_SECONDS the hand counts as
        lowered (the same letter may be signed again); after WORD_GAP_SECONDS
        the word ends.
        """
        if self.no_hand_since is None:
            self.no_hand_since = now
        gap = now - self.no_hand_since
        if gap >= self.release_seconds:
            self._reset_hold()
            self.last_added = None
        if self.current and gap >= self.word_gap_seconds:
            return self.finish_word()
        return None

    def interrupt(self):
        """
        Forget timing after a pause (translation stopped, camera restarted), so
        an old timer can neither add a letter nor end the word by itself.
        The text and the "already added" letter are kept.
        """
        self._reset_hold()
        self.no_hand_since = None

    def finish_word(self):
        """
        End the word being spelled (like pressing space).

        Returns:
            the finished word, or None if nothing was being spelled.
        """
        if not self.current:
            return None
        word, self.current = self.current, ""
        self.last_word_confidence = min(self.current_conf) if self.current_conf else 0.0
        self.current_conf = []
        self.words.append(word)
        self.words_conf.append(self.last_word_confidence)
        # last_added is kept: a letter still being held is not added to the
        # new word; lower the hand or sign another letter first.
        return word

    def backspace(self):
        """
        Delete the last letter; on an empty word, reopen the previous word.
        A wrong letter that is still being held is not added straight back:
        lower the hand (or sign another letter) first.
        """
        if self.current:
            self.current = self.current[:-1]
            if self.current_conf:
                self.current_conf.pop()
        elif self.words:
            self.current = self.words.pop()
            word_conf = self.words_conf.pop() if self.words_conf else 0.0
            self.current_conf = [word_conf] * len(self.current)

    def text(self):
        """All the text: finished words plus the word being spelled, space-separated."""
        return " ".join(self.words + ([self.current] if self.current else []))

    def view(self, max_words=None):
        """
        Everything the page needs to draw the spelling bar.

        Args:
            max_words: show at most this many words, counting the word being
                spelled (None = all). Older words stay in the history.
        Returns:
            dict with words (list), current (str), letter (str or None),
            confidence (0-1), progress (0-1) and holding (bool).
        """
        words = list(self.words)
        if max_words:
            keep = max_words - 1 if self.current else max_words
            words = words[-keep:] if keep > 0 else []
        return {"words": words, "current": self.current,
                "letter": self.letter, "confidence": round(self.confidence, 3),
                "progress": round(self.progress, 2),
                "holding": self.candidate is not None}


def malayalam_for(word, mapping):
    """
    Malayalam for a spelled word, if signs.json has that English word.

    Args:
        word: spelled word, e.g. "WATER".
        mapping: Translator.mapping (label -> {"en": ..., "ml": ...}).
    Returns:
        the Malayalam text (e.g. "വെള്ളം"), or the word itself if it is not known.
    """
    for entry in mapping.values():
        if entry["en"] and entry["en"].lower() == word.lower():
            return entry["ml"]
    return word


def load_letters_model(models_dir=config.MODELS_DIR):
    """
    Load the fingerspelling model and its labels, if they exist.

    Args:
        models_dir: folder holding isl_letters.keras and letters_labels.json.
    Returns:
        (model, labels), or (None, []) when train_letters.py has not been run.
    """
    model_path = Path(models_dir) / config.LETTERS_MODEL_PATH.name
    labels_path = Path(models_dir) / config.LETTERS_LABELS_PATH.name
    if not (model_path.exists() and labels_path.exists()):
        return None, []
    import keras
    model = keras.models.load_model(model_path)
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    return model, labels
