"""Tests for src/llm.py (the LLM sentence step). No Ollama needed: a fake
client stands in for it, and one test uses a closed port to check that a
missing Ollama is handled."""

import json
import socket
import time

import config
from src.llm import (ENGLISH, MALAYALAM, PROMPTS, OllamaClient, SentenceRefiner, build_prompt,
                     parse_reply)
from src.translator import Translator
from src.web_server import Engine


def reply(en, ml):
    """The JSON text the model sends back."""
    return json.dumps({"en": en, "ml": ml}, ensure_ascii=False)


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

    def generate(self, words, language=ENGLISH):
        self.calls.append((list(words), language))
        if self.fail:
            raise OSError("connection refused")
        return self.answers.get(" ".join(words), reply("Sentence.", "വാക്യം."))


def wait_for(refiner, words, language=ENGLISH, timeout=2.0):
    """Wait until the background thread has answered (or the time is up)."""
    end = time.time() + timeout
    while refiner.result(words, language) is None and time.time() < end:
        time.sleep(0.01)
    return refiner.result(words, language)


# ---------------------------------------------------------------- prompt and reply

def test_build_prompt():
    assert build_prompt(["Water", "where"]) == "WATER WHERE ->"          # English: upper case
    assert build_prompt(["വെള്ളം", "എവിടെ"], MALAYALAM) == "വെള്ളം എവിടെ ->"


def test_one_prompt_per_input_language():
    assert set(PROMPTS) == {ENGLISH, MALAYALAM}
    assert "Malayalam" in PROMPTS[ENGLISH] and "chandrakkala" in PROMPTS[MALAYALAM]


def test_parse_reply_gives_both_sentences():
    assert parse_reply(reply("Where is the water?", "വെള്ളം എവിടെയാണ്?"), ["W", "W"]) == {
        "en": "Where is the water?", "ml": "വെള്ളം എവിടെയാണ്?"}


def test_parse_reply_cleans_fields():
    text = reply('"Sentence: I need a doctor."\nExplanation: ...', "എനിക്ക് ഡോക്ടറെ വേണം.")
    assert parse_reply(text, ["ME", "DOCTOR", "NEED"])["en"] == "I need a doctor."
    fenced = "<think>hmm</think>```json\n" + reply("Hello.", "ഹലോ.") + "\n```"
    assert parse_reply(fenced, ["HELO"]) == {"en": "Hello.", "ml": "ഹലോ."}


def test_parse_reply_drops_bad_fields():
    assert parse_reply(reply("Hello.", "Hello."), ["HELO"]) == {"en": "Hello.", "ml": None}  # not Malayalam
    story = " ".join(["word"] * (2 + config.LLM_EXTRA_WORDS + 1))
    assert parse_reply(reply(story, "ഹലോ"), ["HELLO"]) == {"en": None, "ml": "ഹലോ"}       # too long


def test_parse_reply_rejects_unusable_answers():
    assert parse_reply("not json", ["HELLO"]) is None
    assert parse_reply("[1, 2]", ["HELLO"]) is None
    assert parse_reply(reply("", ""), ["HELLO"]) is None


# ---------------------------------------------------------------- SentenceRefiner

def test_refiner_gives_the_sentences_in_the_background():
    client = FakeClient({"WATR WHERE": reply("Where is the water?", "വെള്ളം എവിടെയാണ്?")})
    refiner = SentenceRefiner(client)
    assert refiner.start() == "fake-model ready"
    refiner.request(["WATR", "WHERE"])
    assert wait_for(refiner, ["WATR", "WHERE"]) == {"en": "Where is the water?",
                                                     "ml": "വെള്ളം എവിടെയാണ്?"}
    refiner.request(["WATR", "WHERE"])                 # already known: not asked again
    time.sleep(0.05)
    assert client.calls == [(["WATR", "WHERE"], ENGLISH)]


def test_refiner_keeps_languages_apart():
    client = FakeClient({"അമമ": reply("Mother", "അമ്മ")})
    refiner = SentenceRefiner(client)
    refiner.start()
    assert refiner.refine_now(["അമമ"], MALAYALAM) == {"en": "Mother", "ml": "അമ്മ"}
    assert refiner.result(["അമമ"], ENGLISH) is None    # a different request
    assert client.calls == [(["അമമ"], MALAYALAM)]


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


def test_no_words_no_request():
    client = FakeClient()
    refiner = SentenceRefiner(client)
    refiner.start()
    assert refiner.refine_now([]) is None and refiner.refine_now(["  "]) is None
    assert client.calls == []


def test_check_reports_ollama_not_running():
    with socket.socket() as s:                         # a free port nobody listens on
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ok, message = OllamaClient(url=f"http://127.0.0.1:{port}").check()
    assert not ok and "not running" in message


# ---------------------------------------------------------------- the website engine

def test_engine_shows_llm_sentences_and_raw_words(tmp_path):
    refiner = SentenceRefiner(FakeClient({"Hello": reply("Hello there.", "ഹലോ, സുഹൃത്തേ.")}))
    refiner.start()
    engine = Engine(None, config.SIGNS, Translator(), None, data_dir=tmp_path,
                    recordings_dir=tmp_path / "recordings", refiner=refiner)
    engine.simulate()                                  # demo sign "hello"
    engine.snapshot()                                  # sends the request
    wait_for(refiner, ["Hello"])
    s = engine.snapshot()
    assert s["english"] == "Hello there." and s["malayalam"] == "ഹലോ, സുഹൃത്തേ."
    assert s["signed"] == "Hello" and s["signed_ml"] == "നമസ്കാരം"   # raw words kept
    assert s["llm"]["state"] in ("ready", "busy")


def test_engine_keeps_raw_malayalam_if_llm_gives_none(tmp_path):
    refiner = SentenceRefiner(FakeClient({"Hello": reply("Hello there.", "Hello")}))
    refiner.start()
    engine = Engine(None, config.SIGNS, Translator(), None, data_dir=tmp_path,
                    recordings_dir=tmp_path / "recordings", refiner=refiner)
    engine.simulate()
    engine.snapshot()
    wait_for(refiner, ["Hello"])
    s = engine.snapshot()
    assert s["english"] == "Hello there." and s["malayalam"] == "നമസ്കാരം"


def test_engine_without_llm_shows_raw_words(tmp_path):
    engine = Engine(None, config.SIGNS, Translator(), None, data_dir=tmp_path,
                    recordings_dir=tmp_path / "recordings")
    engine.simulate()
    s = engine.snapshot()
    assert s["english"] == s["signed"] == "Hello" and s["llm"]["state"] == "off"
