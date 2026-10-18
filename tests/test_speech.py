"""Tests for src/speech.py that don't make any sound."""

from src.speech import Speaker, build_command


def test_build_command_selects_language():
    cmd = build_command("ml-IN")
    assert cmd[0] == "powershell"
    assert "'ml-IN'" in cmd[-1]
    # text is read from stdin, never pasted into the command
    assert "ReadToEnd" in cmd[-1]


def test_disabled_speaker_does_nothing():
    sp = Speaker.__new__(Speaker)          # skip voice detection
    sp.enabled, sp.malayalam, sp._process = False, False, None
    assert sp.say("Hello") is False
    assert not sp.is_busy()


def test_empty_sentence_is_not_spoken():
    sp = Speaker.__new__(Speaker)
    sp.enabled, sp.malayalam, sp._process = True, False, None
    assert sp.say("   ") is False
