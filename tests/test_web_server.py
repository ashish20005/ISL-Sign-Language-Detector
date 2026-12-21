"""Tests for src/web_server.py (the SignBridge website). No webcam or model needed:
the engine runs in demo mode and the server listens on a free port."""

import json
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

import config
from src.translator import Translator
from src.web_server import (Engine, LatestFrameReader, RateMeter, count_samples,
                            full_speed_on_windows, gesture_status, make_server, static_path)


class FakeSpeaker:
    """Stands in for src.speech.Speaker: remembers what it was asked to say."""

    def __init__(self):
        self.enabled = True
        self.said = []

    def say(self, english, malayalam=""):
        self.said.append((english, malayalam))
        return True


# ---------------------------------------------------------------- gesture_status

def test_status_camera_off():
    assert gesture_status(False, True, False, None, 0, 0, 0) == ("Camera off", "off")


def test_status_paused():
    assert gesture_status(True, False, False, None, 0, 0, 0)[1] == "off"


def test_status_collecting():
    text, level = gesture_status(True, True, False, None, 0, 10, 1)
    assert text == f"Collecting frames 10/{config.SEQ_LEN}" and level == "busy"


def test_status_idle_label_is_waiting():
    text, level = gesture_status(True, True, False, config.IDLE_LABEL, 0.99, config.SEQ_LEN, 0)
    assert text == "Waiting for a gesture" and level == "idle"


def test_status_confident_sign():
    text, level = gesture_status(True, True, False, "hello", 0.95, config.SEQ_LEN, 1, threshold=0.8)
    assert text == "Detected: hello (95%)" and level == "good"


def test_status_unsure_sign():
    assert gesture_status(True, True, False, "hello", 0.5, config.SEQ_LEN, 1, threshold=0.8)[1] == "busy"


def test_status_demo_reports_hands():
    assert "2 hands detected" in gesture_status(True, True, True, None, 0, 0, 2)[0]


# ---------------------------------------------------------------- full speed

def test_full_speed_is_accepted_on_windows():
    # On Windows both settings must be accepted; elsewhere it does nothing.
    assert full_speed_on_windows() is (sys.platform == "win32")


# ---------------------------------------------------------------- RateMeter

def test_rate_meter_counts_real_frames():
    meter = RateMeter()
    meter.start = 0.0
    for i in range(1, 31):                       # 30 frames in 1 second
        rate = meter.tick(now=i / 30)
    assert abs(rate - 30) < 0.01


def test_rate_meter_is_not_fooled_by_bursts():
    # 5 frames in a second, four of them 1 ms apart: the honest rate is 5, even
    # though the average of 1/gap would be in the hundreds.
    meter = RateMeter()
    meter.start = 0.0
    for now in (0.001, 0.002, 0.003, 0.004, 1.0):
        rate = meter.tick(now=now)
    assert abs(rate - 5) < 0.01


# ---------------------------------------------------------------- LatestFrameReader

class FakeCap:
    """Stands in for cv2.VideoCapture: frames 1, 2, 3, ... every `gap` seconds,
    then read() fails after `count` frames (like an unplugged camera)."""

    def __init__(self, count, gap=0.01):
        self.count, self.gap, self.n = count, gap, 0

    def read(self):
        time.sleep(self.gap)
        if self.n >= self.count:
            return False, None
        self.n += 1
        return True, self.n


def test_reader_skips_to_newest_frame():
    reader = LatestFrameReader(FakeCap(count=1000))
    first = reader.latest(after=0)
    time.sleep(0.2)                                # a slow loop: ~20 frames arrive meanwhile
    frame_id, frame, _ = reader.latest(after=first[0])
    reader.stop()
    assert frame_id - first[0] > 5                 # it jumped ahead, not to the next queued one
    assert frame == frame_id                       # and it is the newest picture


def test_reader_never_returns_the_same_frame_twice():
    reader = LatestFrameReader(FakeCap(count=1000, gap=0.05))
    frame_id = reader.latest(after=0)[0]
    assert reader.latest(after=frame_id, timeout=0.001) is None   # nothing newer yet
    reader.stop()


def test_reader_reports_a_lost_camera():
    reader = LatestFrameReader(FakeCap(count=2))
    time.sleep(0.1)
    last = reader.latest(after=0)[0]
    assert reader.latest(after=last, timeout=0.5) is None and not reader.ok
    reader.stop()


# ---------------------------------------------------------------- static files

def test_static_root_is_index():
    assert static_path("/").name == "index.html"


def test_static_blocks_files_outside_web_dir():
    assert static_path("/../config.py") is None
    assert static_path("/..%2Fconfig.py") is None


def test_static_serves_malayalam_font():
    assert static_path("/fonts/NotoSansMalayalam-Regular.ttf") == config.MALAYALAM_FONT


# ---------------------------------------------------------------- engine (demo mode)

@pytest.fixture
def engine(tmp_path):
    # data_dir in a temporary folder: tests never touch the real data/
    return Engine(None, config.SIGNS, Translator(), FakeSpeaker(), data_dir=tmp_path,
                  recordings_dir=tmp_path / "recordings")


def test_simulate_adds_demo_sign(engine):
    engine.simulate()
    s = engine.snapshot()
    assert s["demo"] and s["english"] == "Hello" and s["malayalam"] == "നമസ്കാരം"
    assert s["history"][0]["demo"] and s["history"][0]["confidence"] is None


def test_clear_keeps_history_reset_clears_all(engine):
    engine.simulate()
    engine.clear()
    assert engine.snapshot()["english"] == "" and len(engine.snapshot()["history"]) == 1
    engine.reset()
    assert engine.snapshot()["history"] == []


def test_real_sign_records_confidence(engine):
    with engine.lock:
        engine.add_sign("water", 0.93)
    last = engine.snapshot()["last"]
    assert last["en"] == "Water" and last["confidence"] == 0.93 and not last["demo"]


def test_signs_list_skips_idle(engine):
    labels = [s["label"] for s in engine.signs()]
    assert config.IDLE_LABEL not in labels and "hello" in labels


# ---------------------------------------------------------------- HTTP

@pytest.fixture
def server(engine):
    srv = make_server(engine, port=0)                  # any free port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", engine
    srv.shutdown()
    srv.server_close()


def request(url, method="GET", headers=None):
    """Return (status, body bytes) without raising on HTTP errors."""
    req = urllib.request.Request(url, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_http_serves_page(server):
    url, _ = server
    code, body = request(url + "/")
    assert code == 200 and b"SignBridge" in body


def test_http_state_and_simulate(server):
    url, _ = server
    code, body = request(url + "/api/simulate", "POST")
    assert code == 200
    state = json.loads(request(url + "/api/state")[1])
    assert state["english"] == "Hello" and state["malayalam"] == "നമസ്കാരം"


def test_http_speak_uses_sentence(server):
    url, engine = server
    request(url + "/api/simulate", "POST")
    request(url + "/api/speak", "POST")
    assert engine.speaker.said == [("Hello", "നമസ്കാരം")]


def test_http_rejects_post_from_other_sites(server):
    url, _ = server
    code, _ = request(url + "/api/reset", "POST", {"Origin": "http://evil.example"})
    assert code == 403


def test_http_unknown_action_and_missing_file(server):
    url, _ = server
    assert request(url + "/api/nope", "POST")[0] == 404
    assert request(url + "/nope.html")[0] == 404


def test_http_frame_is_empty_while_camera_off(server):
    url, _ = server
    assert request(url + "/frame.jpg?after=0")[0] == 204


def test_wait_for_frame_gives_only_newer_frames(engine):
    with engine.new_frame:
        engine.jpeg, engine.frame_id = b"jpeg", 5
    assert engine.wait_for_frame(after=4) == (5, b"jpeg")
    assert engine.wait_for_frame(after=5, timeout=0.05) is None   # nothing newer yet


# ---------------------------------------------------------------- Record page

HAND = np.ones(config.NUM_FEATURES, dtype=np.float32)      # both hands visible
NO_HAND = np.zeros(config.NUM_FEATURES, dtype=np.float32)  # no hands


def record_sample(engine, features, start):
    """Helper: run one countdown and SEQ_LEN recorded frames. Returns the next time."""
    with engine.lock:
        engine.record_frame(features, start)                          # starts the countdown
        engine.record_frame(features, start + config.COUNTDOWN_FIRST + 1)   # countdown over
        for i in range(config.SEQ_LEN):
            engine.record_frame(features, start + config.COUNTDOWN_FIRST + 2 + i * 0.03)
    return start + 100


def test_count_samples_splits_own_and_imported(tmp_path):
    (tmp_path / "hello").mkdir()
    for name in ("0.npy", "1.npy", "include_0.npy", "notes.txt"):
        (tmp_path / "hello" / name).write_bytes(b"")
    counts = count_samples(tmp_path, ["hello", "water"])
    assert counts == {"hello": {"own": 2, "imported": 1}, "water": {"own": 0, "imported": 0}}


def test_recording_saves_a_sample_in_collect_data_format(engine, tmp_path):
    engine.start_recording("hello", 2)
    record_sample(engine, HAND, 0.0)
    saved = np.load(tmp_path / "hello" / "0.npy")
    assert saved.shape == (config.SEQ_LEN, config.NUM_FEATURES) and saved.dtype == np.float32
    state = engine.snapshot()
    assert state["recording"]["done"] == 1 and state["recording"]["phase"] == "countdown"
    assert {"label": "hello", "own": 1}.items() <= next(
        s for s in state["samples"] if s["label"] == "hello").items()


def test_recording_stops_after_the_target(engine, tmp_path):
    engine.start_recording("water", 2)
    t = record_sample(engine, HAND, 0.0)
    with engine.lock:                              # the second countdown is the short one
        engine.record_frame(HAND, t)
        for i in range(config.SEQ_LEN + 1):
            engine.record_frame(HAND, t + config.COUNTDOWN_BETWEEN + 1 + i * 0.03)
    assert sorted(p.name for p in (tmp_path / "water").iterdir()) == ["0.npy", "1.npy"]
    assert engine.snapshot()["recording"] is None
    assert "Finished water" in engine.snapshot()["record_message"]


def test_recording_never_overwrites_existing_files(engine, tmp_path):
    (tmp_path / "hello").mkdir()
    np.save(tmp_path / "hello" / "7.npy", np.zeros((1, 1)))
    engine.start_recording("hello", 1)
    record_sample(engine, HAND, 0.0)
    assert (tmp_path / "hello" / "8.npy").exists()


def test_sign_without_hands_is_not_saved(engine, tmp_path):
    engine.start_recording("hello", 1)
    record_sample(engine, NO_HAND, 0.0)
    assert not (tmp_path / "hello").exists() or not list((tmp_path / "hello").iterdir())
    assert engine.snapshot()["record_message"].startswith("Not saved")
    assert engine.snapshot()["recording"]["done"] == 0          # it tries again


def test_nothing_class_is_saved_without_hands(engine, tmp_path):
    engine.start_recording(config.IDLE_LABEL, 1)
    record_sample(engine, NO_HAND, 0.0)
    assert (tmp_path / config.IDLE_LABEL / "0.npy").exists()


def test_countdown_frames_are_not_recorded(engine):
    engine.start_recording("hello", 1)
    with engine.lock:
        engine.record_frame(HAND, 0.0)
        engine.record_frame(HAND, 1.0)             # still counting down
    view = engine.snapshot()["recording"]
    assert view["phase"] == "countdown" and view["frames"] == 0


def test_undo_deletes_only_this_sessions_newest_file(engine, tmp_path):
    (tmp_path / "hello").mkdir()
    np.save(tmp_path / "hello" / "0.npy", np.zeros((1, 1)))     # recorded earlier
    engine.start_recording("hello", 3)
    record_sample(engine, HAND, 0.0)                              # saves 1.npy
    assert engine.undo_last_sample()
    assert sorted(p.name for p in (tmp_path / "hello").iterdir()) == ["0.npy"]
    assert not engine.undo_last_sample()                          # 0.npy is never touched
    assert (tmp_path / "hello" / "0.npy").exists()


def test_stop_recording_keeps_saved_files(engine, tmp_path):
    engine.start_recording("hello", 5)
    record_sample(engine, HAND, 0.0)
    engine.stop_recording()
    assert engine.snapshot()["recording"] is None
    assert (tmp_path / "hello" / "0.npy").exists()


@pytest.mark.parametrize("sign, count", [("not_a_sign", 5), ("hello", 0),
                                         ("hello", 500), ("hello", "abc")])
def test_start_recording_rejects_bad_input(engine, sign, count):
    with pytest.raises(ValueError):
        engine.start_recording(sign, count)
    assert engine.snapshot()["recording"] is None


def test_http_record_start_rejects_unknown_sign(server):
    url, engine = server
    req = urllib.request.Request(url + "/api/record/start", method="POST",
                                 data=json.dumps({"sign": "nope", "count": 3}).encode(),
                                 headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req, timeout=5)
    assert err.value.code == 400 and "Unknown sign" in json.loads(err.value.read())["error"]
    assert not engine.camera_on()                   # the camera was not started


def test_http_rejects_broken_json(server):
    url, _ = server
    req = urllib.request.Request(url + "/api/record/stop", method="POST", data=b"{not json")
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req, timeout=5)
    assert err.value.code == 400


# ---------------------------------------------------------------- Spell mode

class FakeLettersModel:
    """Stands in for the letters model: always predicts `letter` with 99%."""

    def __init__(self, labels, letter):
        self.labels, self.letter = labels, letter

    def predict_on_batch(self, x):
        out = np.full((len(x), len(self.labels)), 0.01 / (len(self.labels) - 1))
        out[:, self.labels.index(self.letter)] = 0.99
        return out


@pytest.fixture
def speller_engine(tmp_path):
    labels = ["A", "T", "W", "E", "R"]
    return Engine(None, config.SIGNS, Translator(), FakeSpeaker(), data_dir=tmp_path,
                  letters_model=FakeLettersModel(labels, "A"), letter_labels=labels,
                  letters_dir=tmp_path / "letters", recordings_dir=tmp_path / "recordings")


def spell(engine, word, start=0.0):
    """Feed frames that spell `word`, then hands down until the word ends."""
    hand = np.ones(config.NUM_FEATURES, dtype=np.float32)
    t = start
    with engine.lock:
        for letter in word:
            engine.letters_model.letter = letter
            for _ in range(12):                       # 1.2 s of holding
                engine.spell_frame(hand, 1, t)
                t += 0.1
            engine.spell_frame(hand * 0, 0, t)        # brief hand drop between letters
            t += 0.1
        for _ in range(12):                           # hands down: end the word
            engine.spell_frame(hand * 0, 0, t)
            t += 0.1
    return t


def test_spell_mode_is_default_when_only_letters_model_exists(speller_engine):
    s = speller_engine.snapshot()
    assert s["mode"] == "spell" and s["can_spell"] and not s["can_words"] and not s["demo"]


def test_spelling_a_known_word_gives_malayalam(speller_engine):
    spell(speller_engine, "WATER")
    s = speller_engine.snapshot()
    assert s["english"] == "WATER" and s["malayalam"] == "വെള്ളം"
    assert s["history"][-1]["en"] == "WATER"


def test_space_backspace_and_clear(speller_engine):
    speller_engine.speller.current = "TEA"
    speller_engine.spell_backspace()
    speller_engine.spell_space()
    s = speller_engine.snapshot()
    assert s["english"] == "TE" and s["history"][-1]["en"] == "TE"
    speller_engine.clear()
    assert speller_engine.snapshot()["english"] == ""


def test_repeat_letter_action(speller_engine):
    speller_engine.speller.current = "HEL"
    speller_engine.spell_repeat()
    assert speller_engine.snapshot()["english"] == "HELL"


def test_record_page_records_a_letter_for_train_letters(speller_engine, tmp_path):
    letters = [s["label"] for s in speller_engine.snapshot()["letter_samples"]]
    assert letters == ["letter:A", "letter:T", "letter:W", "letter:E", "letter:R"]
    speller_engine.start_recording("letter:W", 2)
    assert speller_engine.snapshot()["recording"]["en"] == "Letter W"
    record_sample(speller_engine, HAND, 0.0)
    saved = np.load(tmp_path / "letters" / "W" / "0.npy")
    assert saved.shape == (config.SEQ_LEN, config.NUM_FEATURES)
    assert not (tmp_path / "W").exists()                   # not mixed with word signs
    w = next(s for s in speller_engine.snapshot()["letter_samples"] if s["label"] == "letter:W")
    assert w["own"] == 1
    assert speller_engine.undo_last_sample()
    assert speller_engine.snapshot()["recording"]["done"] == 0
    assert list((tmp_path / "letters" / "W").iterdir()) == []


def test_record_page_rejects_unknown_letters(speller_engine, engine):
    with pytest.raises(ValueError):
        speller_engine.start_recording("letter:Q", 5)      # not a label of this model
    with pytest.raises(ValueError):
        engine.start_recording("letter:A", 5)              # no letters model at all


def test_letter_debug_lists_top_letters_and_slots():
    import numpy as np
    import config
    from src.web_server import letter_debug
    features = np.zeros(config.NUM_FEATURES, dtype=np.float32)
    features[config.HAND_FEATURES + 5] = 0.3                 # a hand in slot 2 only
    d = letter_debug(features, np.array([0.1, 0.7, 0.2]), ["A", "B", "C"])
    assert [t["letter"] for t in d["top"]] == ["B", "C", "A"]
    assert d["slots"] == [False, True]
    assert letter_debug(features, None, ["A"])["top"] == []


def test_spell_status_texts(speller_engine):
    from src.web_server import spell_status
    view = speller_engine.speller.view()
    assert spell_status(True, True, False, 1, view)[1] == "off"          # no model
    assert "Show a letter" in spell_status(True, True, True, 0, view)[0]


def test_http_mode_switch(server):
    url, engine = server
    req = urllib.request.Request(url + "/api/mode", method="POST",
                                 data=json.dumps({"mode": "spell"}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        assert json.loads(r.read())["state"]["mode"] == "spell"
    assert engine.snapshot()["demo"]                  # no letters model in this engine
    bad = urllib.request.Request(url + "/api/mode", method="POST",
                                 data=json.dumps({"mode": "x"}).encode())
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(bad, timeout=5)
    assert err.value.code == 400


def test_engine_rejects_unknown_mode(tmp_path):
    with pytest.raises(ValueError):
        Engine(None, config.SIGNS, Translator(), FakeSpeaker(), data_dir=tmp_path, mode="x")


def test_spelled_word_ended_by_hands_down_keeps_its_confidence(speller_engine):
    spell(speller_engine, "TEA")
    assert speller_engine.snapshot()["history"][-1]["confidence"] == 0.99


def test_spell_subtitle_shows_only_the_latest_words(speller_engine):
    n = config.MAX_SENTENCE_WORDS
    speller_engine.speller.words = [f"W{i}" for i in range(n + 3)]
    s = speller_engine.snapshot()
    assert s["english"].split() == [f"W{i}" for i in range(3, n + 3)]
    assert len(s["spell"]["words"]) == n


def test_simulate_does_nothing_in_spell_mode(engine):
    engine.set_mode("spell")                          # no letters model: demo
    engine.simulate()
    assert engine.snapshot()["english"] == "" and engine.snapshot()["history"] == []


# ---------------------------------------------------------------- session recordings

def start_named(url, name="Test session"):
    """POST /api/session/start with a name; returns (status, json)."""
    req = urllib.request.Request(url + "/api/session/start", method="POST",
                                 data=json.dumps({"name": name}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def upload(url, sid, body=b"webm-video-bytes", ctype="video/webm;codecs=vp9", headers=None):
    """POST a video to /api/session/stop; returns (status, json)."""
    h = {"Content-Type": ctype, "X-Session-Id": sid or ""}
    h.update(headers or {})
    req = urllib.request.Request(url + "/api/session/stop", method="POST", data=body, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_session_collects_translations_with_times(engine):
    sid = engine.start_session("Morning practice")
    engine.simulate()                                  # demo sign during the recording
    s = engine.session
    assert s["id"] == sid and len(s["items"]) == 1
    item = s["items"][0]
    assert item["en"] == "Hello" and item["demo"] is True and 0 <= item["t"] < 5
    assert engine.snapshot()["session_active"] and engine.snapshot()["session_id"] == sid


def test_stop_camera_ends_session_and_spelled_word(speller_engine):
    speller_engine.start_session("Spelling test")
    speller_engine.speller.current = "AT"
    speller_engine.stop_camera()
    s = speller_engine.session
    assert s["ended"] is not None
    assert [i["en"] for i in s["items"]] == ["AT"]      # the unfinished word was kept
    assert not speller_engine.snapshot()["session_active"]


def test_http_full_recording_flow(server):
    url, engine = server
    start_named(url)
    sid = json.loads(request(url + "/api/state")[1])["session_id"]
    request(url + "/api/simulate", "POST")
    code, data = upload(url, sid)
    assert code == 200 and data["recording"]["english"] == "Hello"
    assert data["recording"]["malayalam"] == "നമസ്കാരം"
    listed = json.loads(request(url + "/api/recordings")[1])
    assert [r["id"] for r in listed] == [sid]
    assert engine.session is None

    code, body = request(url + f"/recordings/{sid}.webm")
    assert code == 200 and body == b"webm-video-bytes"
    code, body = request(url + f"/recordings/{sid}.webm", headers={"Range": "bytes=5-9"})
    assert code == 206 and body == b"video"
    code, _ = request(url + f"/recordings/{sid}.webm", headers={"Range": "bytes=999-"})
    assert code == 416

    req = urllib.request.Request(url + "/api/recordings/delete", method="POST",
                                 data=json.dumps({"id": sid}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        assert r.status == 200
    assert json.loads(request(url + "/api/recordings")[1]) == []
    assert request(url + f"/recordings/{sid}.webm")[0] == 404


def test_http_upload_is_refused_when_wrong(server):
    url, engine = server
    assert upload(url, "20990101-000000")[0] == 400            # no such session
    start_named(url)
    sid = engine.session_id()
    assert upload(url, sid, ctype="text/html")[0] == 400       # not a video
    assert engine.session is None                              # bad upload: session dropped
    start_named(url)
    assert upload(url, engine.session_id(), body=b"")[0] == 400   # empty video
    assert engine.list_recordings() == []
    assert not list((engine.recordings_dir).glob("*.part"))     # no half files left


def test_http_upload_from_other_site_is_refused(server):
    url, engine = server
    start_named(url)
    code, _ = upload(url, engine.session_id(), headers={"Origin": "http://evil.example"})
    assert code == 403 and engine.session is not None


def test_http_recording_files_are_protected(server):
    url, _ = server
    assert request(url + "/recordings/../config.py")[0] == 404
    assert request(url + "/recordings/20261215-163012.json")[0] == 404
    req = urllib.request.Request(url + "/api/recordings/delete", method="POST",
                                 data=json.dumps({"id": "../../config"}).encode(),
                                 headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req, timeout=5)
    assert err.value.code == 400


# ---------------------------------------------------------------- named translations

def test_translation_is_off_until_a_named_session_starts(engine):
    assert engine.snapshot()["translating"] is False
    engine.start_session("Doctor visit")
    s = engine.snapshot()
    assert s["translating"] is True and s["session_name"] == "Doctor visit"


def test_new_session_starts_with_empty_text(speller_engine):
    speller_engine.start_session("First")
    spell(speller_engine, "TEA")
    assert speller_engine.snapshot()["english"] == "TEA"
    speller_engine.set_translating(False)               # Stop Translation
    assert speller_engine.snapshot()["english"] == "TEA"   # still shown after stopping
    speller_engine.start_session("Second")
    s = speller_engine.snapshot()
    assert s["english"] == "" and s["spell"]["words"] == [] and s["session_name"] == "Second"


def test_stop_translation_ends_the_session_and_keeps_a_spelled_word(speller_engine):
    speller_engine.start_session("Words")
    speller_engine.speller.current = "AT"
    speller_engine.set_translating(False)
    s = speller_engine.session
    assert s["ended"] is not None and [i["en"] for i in s["items"]] == ["AT"]
    assert not speller_engine.snapshot()["session_active"]


def test_stop_camera_switches_translation_off(engine):
    engine.start_session("Camera test")
    engine.stop_camera()
    assert engine.snapshot()["translating"] is False


@pytest.mark.parametrize("name", ["", "   ", None, 42, "x" * 61])
def test_start_session_rejects_bad_names(engine, name):
    with pytest.raises(ValueError):
        engine.start_session(name)
    assert engine.session is None and engine.snapshot()["translating"] is False


def test_http_named_session_is_saved_with_its_name(server):
    url, engine = server
    code, _ = start_named(url, "  Doctor   visit ")
    assert code == 200
    sid = engine.session_id()
    request(url + "/api/simulate", "POST")
    code, data = upload(url, sid)
    assert code == 200 and data["recording"]["name"] == "Doctor visit"
    assert json.loads(request(url + "/api/recordings")[1])[0]["name"] == "Doctor visit"
    assert start_named(url, "")[0] == 400                   # a name is required


# ---------------------------------------------------------------- Malayalam letters

ML_LABELS = ["Ka", "La", "Aa", "Space"]


@pytest.fixture
def ml_engine(tmp_path):
    """Both letter models: English (A, T) and Malayalam (ML_LABELS)."""
    return Engine(None, config.SIGNS, Translator(), FakeSpeaker(), data_dir=tmp_path,
                  letters_model=FakeLettersModel(["A", "T"], "A"), letter_labels=["A", "T"],
                  letters_dir=tmp_path / "letters", recordings_dir=tmp_path / "recordings",
                  ml_letters_model=FakeLettersModel(ML_LABELS, "Ka"),
                  ml_letter_labels=ML_LABELS, ml_letters_dir=tmp_path / "letters_ml")


def spell_labels(engine, labels, start=0.0):
    """Like spell(), with a list of letter labels."""
    hand = np.ones(config.NUM_FEATURES, dtype=np.float32)
    t = start
    with engine.lock:
        for label in labels:
            engine.letters_model.letter = label
            for _ in range(12):
                engine.spell_frame(hand, 1, t)
                t += 0.1
            engine.spell_frame(hand * 0, 0, t)
            t += 0.1
        for _ in range(12):
            engine.spell_frame(hand * 0, 0, t)
            t += 0.1
    return t


def test_malayalam_letters_spell_script(ml_engine):
    s = ml_engine.snapshot()
    assert s["letters_language"] == "english"
    assert s["letter_languages"] == ["english", "malayalam"]
    ml_engine.set_letters_language("malayalam")
    ml_engine.set_translating(True)
    spell_labels(ml_engine, ["Ka", "Aa", "La"])
    s = ml_engine.snapshot()
    assert s["malayalam"] == "കാല" and s["english"] == "kaaala"
    assert s["history"][-1]["ml"] == "കാല" and s["history"][-1]["en"] == "kaaala"
    assert s["spell"]["language"] == "malayalam"


def test_switching_letters_finishes_the_word(ml_engine):
    ml_engine.set_translating(True)
    with ml_engine.lock:
        ml_engine.speller.current = "AT"
    ml_engine.set_letters_language("malayalam")
    s = ml_engine.snapshot()
    assert s["history"][-1]["en"] == "AT"            # the English word was kept
    assert s["spell"]["current"] == "" and s["spell"]["words"] == []
    ml_engine.set_letters_language("english")
    assert ml_engine.snapshot()["letters_language"] == "english"


def test_switching_to_missing_letters_model_is_refused(speller_engine):
    with pytest.raises(ValueError, match="language malayalam"):
        speller_engine.set_letters_language("malayalam")
    with pytest.raises(ValueError):
        speller_engine.set_letters_language("tamil")
    assert speller_engine.snapshot()["letter_languages"] == ["english"]


def test_only_malayalam_model_starts_with_malayalam(tmp_path):
    engine = Engine(None, config.SIGNS, Translator(), FakeSpeaker(), data_dir=tmp_path,
                    recordings_dir=tmp_path / "recordings",
                    ml_letters_model=FakeLettersModel(ML_LABELS, "Ka"), ml_letter_labels=ML_LABELS)
    s = engine.snapshot()
    assert s["mode"] == "spell" and s["letters_language"] == "malayalam" and not s["demo"]


def test_malayalam_spelling_sends_malayalam_words_to_the_llm(ml_engine):
    class Refiner:
        asked = []
        def request(self, words, language): self.asked.append((list(words), language))
        def result(self, words, language):
            return {"en": "Thank you.", "ml": "നന്ദി."} if words else None
        def status(self): return {"state": "ready"}
    ml_engine.refiner = Refiner()
    ml_engine.set_letters_language("malayalam")
    ml_engine.set_translating(True)
    spell_labels(ml_engine, ["La"])
    s = ml_engine.snapshot()
    assert s["english"] == "Thank you." and s["malayalam"] == "നന്ദി."
    assert s["signed"] == "la" and s["signed_ml"] == "ല"       # the raw words are kept
    assert (["ല"], "malayalam") in Refiner.asked


def test_record_page_records_a_malayalam_letter(ml_engine, tmp_path):
    samples = ml_engine.snapshot()["ml_letter_samples"]
    assert [x["label"] for x in samples] == ["letter_ml:" + x for x in ML_LABELS]
    assert samples[0]["ml"] == "ക"
    ml_engine.start_recording("letter_ml:Ka", 1)
    assert ml_engine.snapshot()["recording"]["ml"] == "ക"
    record_sample(ml_engine, HAND, 0.0)
    assert (tmp_path / "letters_ml" / "Ka" / "0.npy").exists()
    assert not (tmp_path / "letters" / "Ka").exists()
    with pytest.raises(ValueError):
        ml_engine.start_recording("letter_ml:Zz", 1)


def test_http_letters_switch(ml_engine):
    server = make_server(ml_engine, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://localhost:{server.server_address[1]}/api/letters"
        req = urllib.request.Request(url, method="POST", data=json.dumps({"language": "malayalam"}).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=5).read()
        assert ml_engine.snapshot()["letters_language"] == "malayalam"
    finally:
        server.shutdown()
        server.server_close()
