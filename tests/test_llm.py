"""Tests for src/llm.py (the LLM sentence step). No Ollama needed: a fake
client stands in for it, and one test uses a closed port to check that a
missing Ollama is handled."""

import socket
import time

import config
from src.llm import (SYSTEM_PROMPT, WORD_PROMPT, OllamaClient, SentenceRefiner, build_prompt,
                     clean_reply, system_prompt)
from src.translator import Translator
from src.web_server import Engine


class FakeClient:
    """Stands in for OllamaClient: answers from a dict, counts the calls."""

    model = "fake-model"

    def __init__(self, answers=None, ok=True, fail=False):
        self.answers = answers or {}
        self.ok, self.fail = ok, fail
        self.calls = []

    def check(self):
        return (True, "fake-model ready") if self.ok else (False, "Ollama is not running")

    def warm_up(self):
        pass

    def generate(self, words):
        self.calls.append(list(words))
        if self.fail:
            raise OSError("connection refused")
        return self.answers.get(" ".join(words), "Sentence.")


def wait_for(refiner, words, timeout=2.0):
    """Wait until the background thread has answered (or the time is up)."""
    end = time.time() + timeout
    while refiner.result(words) is None and time.time() < end:
        time.sleep(0.01)
    return refiner.result(words)


# ---------------------------------------------------------------- prompt and reply

def test_build_prompt_is_upper_case_words():
    assert build_prompt(["Water", "where"]) == "WATER WHERE ->"


def test_single_word_gets_the_spelling_prompt():
    assert system_prompt(["WATR"]) == WORD_PROMPT and build_prompt(["watr"]) == "WATR"
    assert system_prompt(["WATER", "WHERE"]) == SYSTEM_PROMPT


def test_clean_reply_strips_quotes_prefix_and_extra_lines():
    assert clean_reply('"Where is the water?"\nExplanation: ...', ["W", "W"]) == "Where is the water?"
    assert clean_reply("Sentence: I need a doctor.", ["ME", "DOCTOR", "NEED"]) == "I need a doctor."
    assert clean_reply("WATER WHERE -> Where is the water?", ["WATER", "WHERE"]) == "Where is the water?"
    assert clean_reply("<think>hmm</think>Hello.", ["HELO"]) == "Hello."


def test_clean_reply_rejects_empty_and_too_long():
    assert clean_reply("   \n ", ["HELLO"]) is None
    story = " ".join(["word"] * (2 + config.LLM_EXTRA_WORDS + 1))
    assert clean_reply(story, ["HELLO"]) is None


# ---------------------------------------------------------------- SentenceRefiner

def test_refiner_gives_the_sentence_in_the_background():
    client = FakeClient({"WATR WHERE": "Where is the water?"})
    refiner = SentenceRefiner(client)
    assert refiner.start() == "fake-model ready"
    refiner.request(["WATR", "WHERE"])
    assert wait_for(refiner, ["WATR", "WHERE"]) == "Where is the water?"
    refiner.request(["WATR", "WHERE"])                 # already known: not asked again
    time.sleep(0.05)
    assert client.calls == [["WATR", "WHERE"]]


def test_refiner_off_or_unavailable_gives_none():
    off = SentenceRefiner(FakeClient(), enabled=False)
    off.start()
    off.request(["HELLO"])
    assert off.result(["HELLO"]) is None and off.status()["state"] == "off"

    missing = SentenceRefiner(FakeClient(ok=False))
    missing.start()
    missing.request(["HELLO"])
    assert missing.result(["HELLO"]) is None
    assert missing.status()["state"] == "unavailable"
    assert missing.refine_now(["HELLO"]) is None


def test_refiner_error_keeps_raw_words_and_reports_it():
    refiner = SentenceRefiner(FakeClient(fail=True))
    refiner.start()
    assert refiner.refine_now(["HELLO"]) is None
    assert "LLM error" in refiner.status()["message"]


def test_refine_now_waits_for_the_answer():
    refiner = SentenceRefiner(FakeClient({"HELO": "Hello."}))
    refiner.start()
    assert refiner.refine_now(["HELO"]) == "Hello."


def test_check_reports_ollama_not_running():
    with socket.socket() as s:                         # a free port nobody listens on
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ok, message = OllamaClient(url=f"http://127.0.0.1:{port}").check()
    assert not ok and "not running" in message


# ---------------------------------------------------------------- the website engine

def test_engine_shows_llm_sentence_and_raw_words(tmp_path):
    refiner = SentenceRefiner(FakeClient({"Hello": "Hello there."}))
    refiner.start()
    engine = Engine(None, config.SIGNS, Translator(), None, data_dir=tmp_path,
                    recordings_dir=tmp_path / "recordings", refiner=refiner)
    engine.simulate()                                  # demo sign "hello"
    engine.snapshot()                                  # sends the request
    wait_for(refiner, ["Hello"])
    s = engine.snapshot()
    assert s["english"] == "Hello there." and s["signed"] == "Hello"
    assert s["malayalam"] == "നമസ്കാരം"                 # Malayalam unchanged (signs.json)
    assert s["llm"]["state"] in ("ready", "busy")


def test_engine_without_llm_shows_raw_words(tmp_path):
    engine = Engine(None, config.SIGNS, Translator(), None, data_dir=tmp_path,
                    recordings_dir=tmp_path / "recordings")
    engine.simulate()
    s = engine.snapshot()
    assert s["english"] == s["signed"] == "Hello" and s["llm"]["state"] == "off"
