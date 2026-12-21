"""
Spelling: turn a stream of single-frame letter predictions into words.

Used by the website's "Spell" mode together with the fingerspelling models
from src/train_letters.py: English letters A-Z and digits 1-9, or Malayalam
letters (--language malayalam). A "writer" turns the added letter labels into
text: EnglishWriter just joins them ("H","I" -> "HI"); MalayalamWriter turns
labels such as "Ka" + "Aa" into Malayalam script ("കാ") with
malayalam_letters.json.

The rules (simple enough to explain with a webcam in front of you):
  * HOLD a letter steady for LETTER_HOLD_SECONDS -> it is added to the word.
  * A letter is added ONCE. To add the same letter again (the "LL" in HELLO),
    "release" it, then sign it again. Releasing is either:
      - relaxing the hand (no letter is confident) for RELAX_SECONDS, or
      - lowering the hand / taking it out of view for RELEASE_SECONDS.
    Shorter gaps are MediaPipe briefly losing the hand, or the confidence
    dipping for a moment, and are ignored, so a held letter is never doubled.
  * The "Repeat letter" button doubles the last letter straight away.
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


class EnglishWriter:
    """Letters A-Z / 1-9: every label is one character, words are the labels joined."""

    language = "english"
    space_label = None                 # no letter sign that means "end of word"

    def script(self, tokens):
        """The word as shown, e.g. ["H", "I"] -> "HI"."""
        return "".join(tokens)

    def roman(self, tokens):
        """The word in Latin letters (the English line): the same here."""
        return "".join(tokens)

    def symbol(self, label):
        """What to show for one held letter, e.g. "H"."""
        return label


class Speller:
    """Keeps the spelled words and decides when a letter is accepted."""

    def __init__(self, labels, writer=None, threshold=config.SPELL_THRESHOLD,
                 hold_seconds=config.LETTER_HOLD_SECONDS,
                 word_gap_seconds=config.WORD_GAP_SECONDS,
                 release_seconds=config.RELEASE_SECONDS,
                 relax_seconds=config.RELAX_SECONDS):
        """
        Args:
            labels: letter labels in model-output order (models/letters_labels.json).
            writer: EnglishWriter (default) or MalayalamWriter: turns the added
                labels into the shown text.
            threshold: minimum probability for a letter to count.
            hold_seconds: how long a letter must be held to be added.
            word_gap_seconds: how long without hands ends a word.
            release_seconds: how long without hands counts as "hand lowered".
            relax_seconds: how long a hand with no confident letter counts as
                "hand relaxed" (also lets a letter be repeated).
        """
        self.labels = list(labels)
        self.writer = writer if writer is not None else EnglishWriter()
        self.threshold = threshold
        self.hold_seconds = hold_seconds
        self.word_gap_seconds = word_gap_seconds
        self.release_seconds = release_seconds
        self.relax_seconds = relax_seconds
        self.reset()

    def reset(self):
        """Forget all text and the letter being held."""
        # Words are kept as lists of letter LABELS ("Ka", "Aa"), because a
        # Malayalam label is several characters and two labels can join into
        # one written letter. `words` and `current` give them as text.
        self.word_tokens = []      # finished words, e.g. [["H","E","L","L","O"]]
        self.current_tokens = []   # the word being spelled, e.g. ["W","O","R"]
        # Confidence of each added letter, to give every word a confidence
        # (its LEAST sure letter). Kept in step with `words` and `current`.
        self.words_conf = []       # one number per finished word
        self.current_conf = []     # one number per letter of `current`
        self.last_word_confidence = 0.0   # confidence of the word finished last
        self._reset_hold()
        self.last_added = None     # letter just added (not added again while held)
        self.no_hand_since = None  # when the hands left the view
        self.unsure_since = None   # when the hand stopped showing a confident letter

    # The text of the words, made by the writer from the labels. The setters
    # take plain text (one character per letter), handy for English and tests.
    @property
    def words(self):
        """Finished words as text, e.g. ["HELLO"]."""
        return [self.writer.script(t) for t in self.word_tokens]

    @words.setter
    def words(self, texts):
        self.word_tokens = [list(t) for t in texts]

    @property
    def current(self):
        """The word being spelled as text, e.g. "WOR"."""
        return self.writer.script(self.current_tokens)

    @current.setter
    def current(self, text):
        self.current_tokens = list(text)

    def roman_words(self):
        """Finished words in Latin letters (same as `words` for English)."""
        return [self.writer.roman(t) for t in self.word_tokens]

    def roman_current(self):
        """The word being spelled in Latin letters."""
        return self.writer.roman(self.current_tokens)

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
            self.unsure_since = None
            return self._no_hand(now)
        self.no_hand_since = None

        best = int(np.argmax(probabilities))
        self.letter, self.confidence = self.labels[best], float(probabilities[best])
        if self.confidence < self.threshold:
            self.candidate, self.since, self.progress = None, None, 0.0
            self._relaxed(now)
            return None
        self.unsure_since = None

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
            self.last_added = self.letter
            if self.letter == self.writer.space_label:   # the "Space" sign ends the word
                return self.finish_word()
            self.current_tokens.append(self.letter)
            self.current_conf.append(self.confidence)
        return None

    def _relaxed(self, now):
        """
        The hand is in view but shows no confident letter (between two letters,
        or relaxed). After RELAX_SECONDS the letter counts as released, so the
        same letter may be signed again (the "LL" in HELLO) without hiding the
        hand. A shorter dip is ignored, so a held letter is never doubled.
        """
        if self.unsure_since is None:
            self.unsure_since = now
        if now - self.unsure_since >= self.relax_seconds:
            self.last_added = None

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
        self.unsure_since = None

    def repeat_letter(self):
        """
        Add the last letter of the word again ("Repeat letter" button), e.g.
        HEL -> HELL. Does nothing when no word is being spelled.
        """
        if self.current_tokens:
            self.current_tokens.append(self.current_tokens[-1])
            self.current_conf.append(self.current_conf[-1] if self.current_conf else 0.0)

    def finish_word(self):
        """
        End the word being spelled (like pressing space).

        Returns:
            the finished word, or None if nothing was being spelled.
        """
        if not self.current_tokens:
            return None
        tokens, self.current_tokens = self.current_tokens, []
        word = self.writer.script(tokens)
        self.last_word_confidence = min(self.current_conf) if self.current_conf else 0.0
        self.current_conf = []
        self.word_tokens.append(tokens)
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
        if self.current_tokens:
            self.current_tokens.pop()
            if self.current_conf:
                self.current_conf.pop()
        elif self.word_tokens:
            self.current_tokens = self.word_tokens.pop()
            word_conf = self.words_conf.pop() if self.words_conf else 0.0
            self.current_conf = [word_conf] * len(self.current_tokens)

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
            dict with words (list), current (str), letter (label or None),
            symbol (how the letter is written, e.g. "ക" for "Ka"),
            confidence (0-1), progress (0-1), holding (bool) and language.
        """
        words = list(self.words)
        if max_words:
            keep = max_words - 1 if self.current else max_words
            words = words[-keep:] if keep > 0 else []
        return {"words": words, "current": self.current,
                "letter": self.letter,
                "symbol": self.writer.symbol(self.letter) if self.letter else None,
                "confidence": round(self.confidence, 3),
                "progress": round(self.progress, 2),
                "holding": self.candidate is not None,
                "language": self.writer.language}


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


# Malayalam: an independent vowel written right after a consonant becomes that
# consonant's vowel sign (ക + ആ -> കാ), as in normal Malayalam writing.
MALAYALAM_VOWEL_SIGNS = {
    "ആ": "\u0d3e", "ഇ": "\u0d3f", "ഈ": "\u0d40", "ഉ": "\u0d41", "ഊ": "\u0d42",
    "ഋ": "\u0d43", "എ": "\u0d46", "ഏ": "\u0d47", "ഐ": "\u0d48", "ഒ": "\u0d4a",
    "ഓ": "\u0d4b", "ഔ": "\u0d4c", "അം": "\u0d02", "അഃ": "\u0d03",
}


def is_malayalam_consonant(char):
    """True for a Malayalam consonant letter, ക (U+0D15) ... ഹ (U+0D39)."""
    return len(char) == 1 and "\u0d15" <= char <= "\u0d39"


class MalayalamWriter:
    """Malayalam letters: labels -> Malayalam script with malayalam_letters.json."""

    language = "malayalam"
    space_label = "Space"              # the dataset's "Space" sign ends the word

    def __init__(self, letters):
        """
        Args:
            letters: dict label -> Malayalam text, e.g. {"Ka": "ക"}. A label
                with no text (null) is shown as its name in brackets, "[E_]".
        """
        self.letters = dict(letters)

    def symbol(self, label):
        """How one letter is written, e.g. "Ka" -> "ക"."""
        return self.letters.get(label) or f"[{label}]"

    def script(self, tokens):
        """
        The word in Malayalam script. A vowel after a consonant is written as
        the consonant's vowel sign: ["Ka", "Aa"] -> "കാ", ["Ma", "Am"] -> "മം".
        Consonants are simply written one after the other (no conjuncts).
        """
        text = ""
        for label in tokens:
            char = self.symbol(label)
            if text and is_malayalam_consonant(text[-1]) and char in MALAYALAM_VOWEL_SIGNS:
                char = MALAYALAM_VOWEL_SIGNS[char]
            text += char
        return text

    def roman(self, tokens):
        """The word in Latin letters for the English line, e.g. ["Ka", "Aa"] -> "kaaa"."""
        return "".join(t.replace("_", "").lower() for t in tokens)


def load_malayalam_letters(path=config.MALAYALAM_LETTERS_JSON):
    """
    Read malayalam_letters.json: {"letters": {label: Malayalam text or null}}.

    Returns:
        dict label -> text (or None), {} if the file is missing.
    """
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))["letters"]


def make_writer(language, letters_json=config.MALAYALAM_LETTERS_JSON):
    """The writer for "english" or "malayalam" (ValueError for anything else)."""
    if language == "english":
        return EnglishWriter()
    if language == "malayalam":
        return MalayalamWriter(load_malayalam_letters(letters_json))
    raise ValueError(f"Unknown letters language: {language!r}")


def load_letters_model(models_dir=config.MODELS_DIR, language="english"):
    """
    Load a fingerspelling model and its labels, if they exist.

    Args:
        models_dir: folder holding the model files (isl_letters.keras and
            letters_labels.json; isl_letters_ml.keras and letters_ml_labels.json
            for Malayalam).
        language: "english" or "malayalam" (config.LETTER_LANGUAGES).
    Returns:
        (model, labels), or (None, []) when train_letters.py has not been run.
    """
    files = config.LETTER_LANGUAGES[language]
    model_path = Path(models_dir) / files["model_path"].name
    labels_path = Path(models_dir) / files["labels_path"].name
    if not (model_path.exists() and labels_path.exists()):
        return None, []
    import keras
    model = keras.models.load_model(model_path)
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    return model, labels
