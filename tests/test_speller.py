"""Tests for src/speller.py: holding letters, repeats, word gaps, editing."""

import numpy as np

from src.speller import Speller, malayalam_for

LABELS = ["A", "B", "L"]


def probs(letter, p=0.99):
    """A model output where `letter` has probability p."""
    out = np.full(len(LABELS), (1 - p) / (len(LABELS) - 1))
    out[LABELS.index(letter)] = p
    return out


def hold(speller, letter, start, seconds, step=0.1):
    """Show `letter` every `step` seconds for `seconds`; returns the end time."""
    t = start
    while t <= start + seconds + 1e-9:
        speller.update(probs(letter), t)
        t += step
    return t


def no_hand(speller, start, seconds, step=0.1):
    """No hand for `seconds`; returns (end time, list of finished words)."""
    t, done = start, []
    while t <= start + seconds + 1e-9:
        word = speller.update(None, t)
        if word:
            done.append(word)
        t += step
    return t, done


def make():
    return Speller(LABELS, threshold=0.9, hold_seconds=0.8, word_gap_seconds=1.0)


def test_letter_added_after_hold_only():
    s = make()
    hold(s, "A", 0.0, 0.5)
    assert s.current == ""                     # not held long enough
    hold(s, "A", 0.6, 0.4)
    assert s.current == "A"


def test_held_letter_added_once():
    s = make()
    hold(s, "A", 0.0, 3.0)
    assert s.current == "A"


def test_flicker_does_not_double_a_held_letter():
    s = make()
    t = hold(s, "L", 0.0, 1.0)
    s.update(probs("B"), t)                    # one stray frame
    hold(s, "L", t + 0.1, 2.0)
    assert s.current == "L"


def test_low_confidence_is_ignored():
    s = make()
    t = 0.0
    while t < 2.0:
        s.update(probs("A", p=0.6), t)
        t += 0.1
    assert s.current == ""


def test_repeat_letter_after_short_hand_drop():
    s = make()
    t = hold(s, "L", 0.0, 1.0)
    t, done = no_hand(s, t, 0.3)               # short drop: no word end
    assert done == []
    hold(s, "L", t, 1.0)
    assert s.current == "LL"


def test_different_letters_spell_a_word_and_gap_ends_it():
    s = make()
    t = hold(s, "B", 0.0, 1.0)
    t = hold(s, "A", t, 1.0)
    t = hold(s, "L", t, 1.0)
    t, done = no_hand(s, t, 1.2)
    assert done == ["BAL"]
    assert s.words == ["BAL"] and s.current == ""
    hold(s, "A", t, 1.0)
    assert s.text() == "BAL A"


def test_backspace_and_reopen_previous_word():
    s = make()
    s.current = "AB"
    s.backspace()
    assert s.current == "A"
    s.finish_word()
    s.backspace()                              # empty word: reopen "A"
    assert s.words == [] and s.current == "A"


def test_view_reports_progress():
    s = make()
    s.update(probs("A"), 0.0)
    s.update(probs("A"), 0.4)
    v = s.view()
    assert v["letter"] == "A" and v["holding"] and 0.45 < v["progress"] < 0.55


def test_malayalam_for_known_and_unknown_words():
    mapping = {"water": {"en": "Water", "ml": "വെള്ളം"}, "nothing": {"en": "", "ml": ""}}
    assert malayalam_for("WATER", mapping) == "വെള്ളം"
    assert malayalam_for("ABEL", mapping) == "ABEL"


def test_brief_tracking_dropout_does_not_double_a_letter():
    s = make()
    t = hold(s, "A", 0.0, 1.0)
    s.update(None, t)                          # MediaPipe loses the hand for 1 frame
    hold(s, "A", t + 0.1, 2.0)
    assert s.current == "A"


def test_space_while_holding_does_not_re_add_the_letter():
    s = make()
    t = hold(s, "A", 0.0, 1.0)
    assert s.finish_word() == "A"
    hold(s, "A", t, 2.0)                       # hand still shows A
    assert s.current == "" and s.words == ["A"]


def test_backspace_while_holding_does_not_re_add_the_letter():
    s = make()
    t = hold(s, "B", 0.0, 1.0)
    s.backspace()                              # wrong letter: delete it
    hold(s, "B", t, 2.0)
    assert s.current == ""
    t, _ = no_hand(s, t + 2.1, 0.3)            # lower the hand: now B can be signed again
    hold(s, "B", t, 1.0)
    assert s.current == "B"


def test_interrupt_stops_an_old_timer_ending_the_word():
    s = make()
    t = hold(s, "A", 0.0, 1.0)
    s.update(None, t)                          # hands go down, then translation pauses
    s.interrupt()
    assert s.update(None, t + 60) is None      # resumes a minute later: word not ended
    assert s.current == "A"


def test_word_confidence_is_its_least_sure_letter():
    s = make()
    t = 0.0
    for letter, p in (("B", 0.99), ("A", 0.93)):
        while t < (1.0 if letter == "B" else 2.0):
            s.update(probs(letter, p), t)
            t += 0.1
    _, done = no_hand(s, t, 1.2)               # word ends by lowering the hands
    assert done == ["BA"]
    assert abs(s.last_word_confidence - 0.93) < 1e-6   # not 0.0


def test_backspace_keeps_confidences_in_step():
    s = make()
    t = hold(s, "B", 0.0, 1.0)
    t = hold(s, "A", t, 1.0)
    s.backspace()                              # remove A
    assert s.current == "B" and len(s.current_conf) == 1
    s.finish_word()
    s.backspace()                              # reopen "B"
    assert s.current == "B" and len(s.current_conf) == 1 and s.words_conf == []


def test_view_shows_only_the_latest_words():
    s = make()
    s.words, s.current = ["ONE", "TWO", "THREE"], "FO"
    assert s.view(max_words=3)["words"] == ["TWO", "THREE"]   # + "FO" = 3 words
    s.current = ""
    assert s.view(max_words=3)["words"] == ["ONE", "TWO", "THREE"]
    assert s.view()["words"] == ["ONE", "TWO", "THREE"]
