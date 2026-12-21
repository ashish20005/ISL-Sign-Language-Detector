"""
SignBridge website: the real-time ISL translator as a web page.

Same pipeline as src/app.py (Capture -> Landmarks -> LSTM -> smoothing ->
signs.json); only the display is different. Everything still runs on this
computer:

  * Python (this file) reads the webcam with OpenCV, finds the hands with
    MediaPipe and runs the LSTM, exactly like the desktop app.
  * The browser page (web/index.html + style.css + app.js) only DISPLAYS the
    result. It fetches the video one frame at a time (/frame.jpg: always the
    NEWEST frame, so the picture never lags behind) and asks for the current
    text a few times a second (/api/state).

Only Python's built-in http.server is used, so no extra packages are needed,
and the server listens on 127.0.0.1 only (other computers can't see the webcam).

Run (from the isl-translator folder):
    .venv\\Scripts\\python src\\web_server.py
Then open http://localhost:8000 (the browser opens by itself).
Without a trained model in models/ the page runs in clearly-labelled demo mode.
"""

import argparse
import itertools
import json
import os
import sys
import threading
import time
import webbrowser
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.app import PredictionSmoother, SentenceBuffer  # noqa: E402
from src.collect_data import next_sample_index  # noqa: E402
from src.landmarks import hand_coverage  # noqa: E402
from src.llm import ENGLISH, MALAYALAM, SentenceRefiner  # noqa: E402
from src.speller import Speller, load_letters_model, make_writer, malayalam_for  # noqa: E402
from src import recordings  # noqa: E402
from src.web_app import load_model  # noqa: E402


# ======================================================================
# Small helper (unit-tested in tests/test_web_server.py)
# ======================================================================

def gesture_status(camera_on, translating, demo, current, confidence, window_fill,
                   hands, threshold=config.CONFIDENCE_THRESHOLD):
    """
    The text and colour of the "Gesture status" pill on the page.

    Args:
        camera_on: True while the webcam is running.
        translating: True while recognition is switched on.
        demo: True when there is no trained model.
        current: label currently predicted (str or None).
        confidence: its probability (float 0-1).
        window_fill: how many of the SEQ_LEN frames are collected.
        hands: number of hands seen in the latest frame (0, 1 or 2).
        threshold: probability needed to call a prediction confident.
    Returns:
        (text, level) — level is one of "off", "idle", "busy", "good";
        the page picks the pill colour from it.
    """
    if not camera_on:
        return "Camera off", "off"
    if not translating:
        return "Press Start Translation to begin", "off"
    if demo:
        if hands:
            return f"{hands} hand{'s' if hands > 1 else ''} detected (no model loaded)", "busy"
        return "Waiting for a gesture", "idle"
    if window_fill < config.SEQ_LEN:
        return f"Collecting frames {window_fill}/{config.SEQ_LEN}", "busy"
    if current is None or current == config.IDLE_LABEL:
        return "Waiting for a gesture", "idle"
    if confidence >= threshold:
        return f"Detected: {current} ({confidence * 100:.0f}%)", "good"
    return f"Unsure: {current} ({confidence * 100:.0f}%)", "busy"


def spell_status(camera_on, translating, has_model, hands, spell,
                 threshold=config.SPELL_THRESHOLD):
    """
    The "Gesture status" pill in Spell mode.

    Args:
        camera_on, translating: as in gesture_status().
        has_model: True when the letters model is loaded.
        hands: number of hands in the latest frame.
        spell: Speller.view() dict.
        threshold: probability needed to count a letter.
    Returns:
        (text, level) like gesture_status().
    """
    if not camera_on:
        return "Camera off", "off"
    if not translating:
        return "Press Start Translation to begin", "off"
    if not has_model:
        return "No letters model (run src/train_letters.py)", "off"
    if not hands:
        if spell["current"]:
            return "Hands down: finishing the word…", "idle"
        if spell.get("language") == "malayalam":
            return "Show a Malayalam letter", "idle"
        return "Show a letter (A–Z, 1–9)", "idle"
    letter, confidence = spell["letter"], spell["confidence"]
    if letter is None or confidence < threshold:
        return "Hold the letter steady…", "busy"
    name = letter
    if spell.get("language") == "malayalam" and spell.get("symbol"):
        name = f"{letter} {spell['symbol']}"          # e.g. "Ka ക"
    if spell["progress"] >= 1.0:
        if letter == "Space":
            return "Space: word finished. Next letter", "good"
        return f"Added: {name}. Next letter, or lower your hands", "good"
    return f"Holding: {name} ({confidence * 100:.0f}%)", "busy"


def letter_debug(features, probabilities, labels, top=3):
    """
    What the letters model sees in one frame (the Spell-mode debug line), to
    find out why a letter is not recognised live.

    Args:
        features: (NUM_FEATURES,) landmark vector (slot 1 = "Left" hand, slot 2 = "Right").
        probabilities: (num_letters,) model output, or None when no hand is seen.
        labels: letter labels in model-output order.
        top: how many of the most likely letters to list.
    Returns:
        dict {"top": [{"letter": "C", "p": 0.42}, ...], "slots": [bool, bool]}.
    """
    hand = config.HAND_FEATURES
    slots = [bool(np.any(features[:hand])), bool(np.any(features[hand:2 * hand]))]
    best = []
    if probabilities is not None:
        for i in np.argsort(probabilities)[::-1][:top]:
            best.append({"letter": labels[int(i)], "p": round(float(probabilities[i]), 3)})
    return {"top": best, "slots": slots}


def full_speed_on_windows():
    """
    Ask Windows never to slow this program down.

    Windows 11 treats a console program as "background work" while you look
    at the browser, and on CPUs with fast and slow cores (e.g. Intel 12th-14th
    gen) moves it to the slow cores at low speed ("power throttling" /
    EcoQoS). Measured here: MediaPipe took 12 ms per frame normally but
    88-160 ms throttled, and ~300 ms with hands in view, which made the video
    and skeleton lag. This switches throttling off for this process and
    raises its priority one step ("above normal").

    Returns:
        True if both settings were accepted; False on other systems or if
        Windows refused (the program still works, just possibly slower).
    """
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class PowerThrottlingState(ctypes.Structure):
        """PROCESS_POWER_THROTTLING_STATE from the Windows API."""
        _fields_ = [("Version", wintypes.ULONG),
                    ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                               ctypes.c_void_p, wintypes.DWORD]
    kernel32.SetProcessInformation.restype = wintypes.BOOL
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetPriorityClass.restype = wintypes.BOOL

    process = kernel32.GetCurrentProcess()
    # Version 1; ControlMask = EXECUTION_SPEED (we decide about speed);
    # StateMask = 0 (meaning: do NOT throttle).
    state = PowerThrottlingState(1, 0x1, 0x0)
    process_power_throttling = 4                  # PROCESS_INFORMATION_CLASS value
    no_throttle = kernel32.SetProcessInformation(process, process_power_throttling,
                                                 ctypes.byref(state), ctypes.sizeof(state))
    above_normal = kernel32.SetPriorityClass(process, 0x8000)   # ABOVE_NORMAL_PRIORITY_CLASS
    return bool(no_throttle) and bool(above_normal)


class RateMeter:
    """
    Honest frames-per-second: counts the frames in each whole second.
    (Averaging 1/gap per frame hides long pauses, so a stuttering video
    could show "34 FPS" while really making 5 frames a second.)
    """

    def __init__(self, window=1.0):
        """Args: window — seconds to count over before updating the rate."""
        self.window = window
        self.count = 0
        self.start = time.perf_counter()
        self.rate = 0.0

    def tick(self, now=None):
        """
        Call once per frame.

        Args:
            now: time in seconds (tests pass it; normally the current time).
        Returns:
            float, frames per second over the last full window.
        """
        now = time.perf_counter() if now is None else now
        self.count += 1
        if now - self.start >= self.window:
            self.rate = self.count / (now - self.start)
            self.count, self.start = 0, now
        return self.rate


def count_samples(data_dir, labels):
    """
    How many training samples each sign already has.

    Args:
        data_dir: the data/ folder.
        labels: sign labels to count.
    Returns:
        dict label -> {"own": n, "imported": m}: own recordings are
        data/<sign>/<n>.npy, imported ones data/<sign>/include_<n>.npy.
    """
    counts = {}
    for label in labels:
        own = imported = 0
        sign_dir = Path(data_dir) / label
        if sign_dir.is_dir():
            for path in sign_dir.glob("*.npy"):
                if path.stem.isdigit():
                    own += 1
                elif path.stem.startswith(config.INCLUDE_PREFIX):
                    imported += 1
        counts[label] = {"own": own, "imported": imported}
    return counts


class LatestFrameReader:
    """
    Reads the webcam in its own thread and keeps ONLY the newest frame.

    Why: when processing one frame (MediaPipe + drawing) takes longer than
    the camera's ~33 ms, for example while hands are visible, the camera
    driver queues the frames we haven't read yet, and cap.read() then hands
    out OLD pictures. Video and skeleton both fall behind real life. Reading
    nonstop here keeps that queue empty; the live loop always gets the
    newest picture, and frames it had no time for are simply skipped.
    """

    def __init__(self, cap):
        """
        Args:
            cap: an opened cv2.VideoCapture (anything with .read()).
        Starts the reading thread straight away.
        """
        self.cap = cap
        self.cond = threading.Condition()
        self.frame = None
        self.frame_id = 0          # goes up by 1 for every frame read
        self.captured_at = 0.0     # time.perf_counter() when the newest frame arrived
        self.ok = True             # False once the camera stops delivering frames
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        """The reading thread: read frames as fast as the camera gives them."""
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            with self.cond:
                if not ok:
                    self.ok = False
                    self.cond.notify_all()
                    return
                self.frame, self.captured_at = frame, time.perf_counter()
                self.frame_id += 1
                self.cond.notify_all()

    def latest(self, after, timeout=1.0):
        """
        The newest frame, if it is newer than frame number `after`.

        Args:
            after: frame_id of the last frame the caller used (0 = none yet).
            timeout: seconds to wait for a newer frame.
        Returns:
            (frame_id, frame, captured_at), or None if no newer frame came in
            time or the camera failed (check .ok to tell which).
            The frame must not be changed in place (cv2.flip makes a copy).
        """
        with self.cond:
            self.cond.wait_for(lambda: self.frame_id > after or not self.ok, timeout)
            if self.frame_id <= after:
                return None
            return self.frame_id, self.frame, self.captured_at

    def stop(self):
        """Stop the reading thread (call before cap.release())."""
        self._stop.set()
        self._thread.join(timeout=2)


# ======================================================================
# The engine: owns the webcam, the model and the sentence
# ======================================================================

class Engine:
    """
    Everything the page can see or change. The live loop runs in its own
    thread (_camera_loop); the web requests read and change the state through
    the methods below. A lock makes sure the two never change the state at
    the same time.
    """

    def __init__(self, model, labels, translator, speaker, camera_index=config.CAMERA_INDEX,
                 threshold=config.CONFIDENCE_THRESHOLD, stable=config.STABLE_PREDICTIONS,
                 data_dir=config.DATA_DIR, letters_model=None, letter_labels=(), mode=None,
                 letters_dir=config.OWN_LETTERS_DIR,
                 recordings_dir=config.RECORDINGS_DIR, refiner=None,
                 ml_letters_model=None, ml_letter_labels=(),
                 ml_letters_dir=config.MALAYALAM_OWN_LETTERS_DIR, letters_language=None):
        """
        Args:
            model: trained Keras model, or None for demo mode.
            labels: label list in model-output order.
            translator: src.translator.Translator.
            speaker: src.speech.Speaker (or anything with .enabled and .say()).
            camera_index: which webcam OpenCV should open.
            threshold, stable: settings for the PredictionSmoother.
            data_dir: where the Record page saves samples (data/<sign>/<n>.npy).
            letters_dir: where it saves LETTER samples (data_letters_own/<letter>/<n>.npy),
                used by train_letters.py together with the image dataset.
            letters_model: fingerspelling model from train_letters.py, or None.
            letter_labels: its label order (models/letters_labels.json).
            mode: "words" (the LSTM) or "spell" (letters). None = "spell" if only
                the letters model exists, else "words".
            recordings_dir: where session recordings are saved (src/recordings.py).
            refiner: src.llm.SentenceRefiner that turns the words into an
                English sentence, or None (LLM off: the raw words are shown).
            ml_letters_model, ml_letter_labels: the Malayalam fingerspelling
                model (train_letters.py --language malayalam) and its labels, or None.
            ml_letters_dir: where the Record page saves Malayalam letter samples.
            letters_language: which letters Spell mode starts with, "english" or
                "malayalam". None = English if that model exists, else Malayalam.
        """
        self.model = model
        self.labels = list(labels)
        self.translator = translator
        self.speaker = speaker
        self.camera_index = camera_index
        self.threshold = threshold
        # The fingerspelling models per language; Spell mode uses one at a time.
        self.letter_models = {"english": (letters_model, list(letter_labels)),
                              "malayalam": (ml_letters_model, list(ml_letter_labels))}
        if letters_language is None:
            letters_language = "malayalam" if (letters_model is None
                                               and ml_letters_model is not None) else "english"
        self._use_letters(letters_language)
        self.refiner = refiner if refiner is not None else SentenceRefiner(enabled=False)
        if mode is None:
            mode = "spell" if (model is None and self.letters_model is not None) else "words"
        if mode not in ("words", "spell"):
            raise ValueError(f"Unknown mode: {mode!r} (use 'words' or 'spell')")
        self.mode = mode
        self.demo = self._is_demo()

        self.lock = threading.Lock()
        self.new_frame = threading.Condition()   # wakes waiting /frame.jpg requests
        self.jpeg = None                         # latest video frame, JPEG bytes
        self.frame_id = 0                        # goes up by 1 for every new frame


        self.smoother = PredictionSmoother(labels, threshold=threshold, stable=stable)
        self.sentence = SentenceBuffer()
        self.history = deque(maxlen=config.HISTORY_MAX)   # newest last
        # Off until a named session starts (session/start), so a new camera
        # run never continues an old translation.
        self.translating = False
        self.current, self.confidence = None, 0.0
        self.window_fill = 0
        self.hands = 0
        self.spell_debug = {"top": [], "slots": [False, False]}   # see letter_debug()
        # Session recording (Start Camera -> Stop Camera on the Translator page):
        # the browser records the video, this dict collects the translations.
        self.recordings_dir = Path(recordings_dir)
        self.session = None
        self.fps = 0.0                           # frames per second of the live loop
        self.delay_ms = 0.0                      # camera -> frame ready to send (smoothed)
        self.process_ms = 0.0                    # MediaPipe time per frame (smoothed)
        self.error = ""
        self.last_label = None                   # last sign added (for "Detected gesture")

        # Record page (same files and rules as src/collect_data.py)
        self.data_dir = Path(data_dir)
        self.rec = None                          # the recording in progress, or None
        self.record_message = ""                 # last result shown on the Record page
        self.saved_this_session = []             # paths saved here, newest last (for Undo)
        self.letters_dir = Path(letters_dir)
        self.letter_labels = list(letter_labels)
        self.ml_letters_dir = Path(ml_letters_dir)
        self.ml_letter_labels = list(ml_letter_labels)
        self.ml_symbols = make_writer("malayalam")   # shows "ക" for "Ka" on the Record page
        self._count_samples()

        self._thread = None
        self._stop = threading.Event()
        # demo mode cycles through every real sign in signs.json order
        self._demo_cycle = itertools.cycle(
            [s for s in translator.mapping if s != config.IDLE_LABEL])

    # ---------------------------------------------------------------- state for the page
    def _is_demo(self):
        """Demo mode = no trained model for the current mode."""
        if self.mode == "spell":
            return self.letters_model is None
        return self.model is None

    def _use_letters(self, language):
        """
        Make Spell mode use the letters model of `language` with a fresh,
        empty speller (lock held, or during __init__).

        Raises:
            ValueError for an unknown language.
        """
        if language not in self.letter_models:
            raise ValueError(f"Unknown letters language: {language!r} (use 'english' or 'malayalam')")
        self.letters_language = language
        self.letters_model, labels = self.letter_models[language]
        self.speller = Speller(labels, writer=make_writer(language))

    def spelling_malayalam(self):
        """True in Spell mode with the Malayalam letters."""
        return self.mode == "spell" and self.letters_language == "malayalam"

    def raw_lines(self):
        """
        The recognised words as they are, before the LLM (lock held):
        (english, malayalam, finished_words).
        Words mode: the LSTM sentence. Spell mode: the spelled words (Malayalam
        only for words that are in signs.json; other words stay in English).
        finished_words = the shown words the LLM may turn into a sentence (a
        word still being spelled is not finished yet); with Malayalam letters
        they are in Malayalam script (see llm_language).
        """
        n = config.MAX_SENTENCE_WORDS                  # the subtitle shows only the newest words
        if self.spelling_malayalam():
            # Malayalam letters: the Malayalam line is the spelled script, the
            # English line the same words in Latin letters.
            sp = self.speller
            roman = sp.roman_words() + ([sp.roman_current()] if sp.current_tokens else [])
            script = sp.words + ([sp.current] if sp.current_tokens else [])
            keep = n - (1 if sp.current_tokens else 0)
            finished = sp.words[-keep:] if keep > 0 else []
            return " ".join(roman[-n:]), " ".join(script[-n:]), finished
        if self.mode == "spell":
            current = [self.speller.current] if self.speller.current else []
            words = self.speller.words + current
            ml = [malayalam_for(w, self.translator.mapping) for w in self.speller.words] + current
            keep = n - len(current)
            finished = self.speller.words[-keep:] if keep > 0 else []
            return " ".join(words[-n:]), " ".join(ml[-n:]), finished
        english, malayalam = self.sentence.lines()
        return english, malayalam, self.sentence.english[-n:]

    def llm_language(self):
        """The language of the words the LLM gets: MALAYALAM for Malayalam letters, else ENGLISH."""
        return MALAYALAM if self.spelling_malayalam() else ENGLISH

    def lines(self):
        """
        The text to show, copy and speak: (english, malayalam).
        Both are the LLM's sentences (src/llm.py) once they are ready, else
        the raw words (English signs/letters: Malayalam word by word from
        signs.json; Malayalam letters: the spelled script).
        """
        english, malayalam, finished = self.raw_lines()
        language = self.llm_language()
        self.refiner.request(finished, language)       # cheap; the LLM runs in its own thread
        reply = self.refiner.result(finished, language)
        if reply is None:
            return english, malayalam
        en, ml = reply["en"] or english, reply["ml"] or malayalam
        if self.mode == "spell" and self.speller.current_tokens:
            # the word being spelled is not finished: add it raw
            sp = self.speller
            if reply["en"]:
                en += " " + (sp.roman_current() if self.spelling_malayalam() else sp.current)
            if reply["ml"]:
                ml += " " + sp.current
        return en, ml

    def camera_on(self):
        """True while the webcam thread is running."""
        return self._thread is not None and self._thread.is_alive()

    def snapshot(self):
        """
        Everything the page shows, as a JSON-ready dict (read by /api/state).
        """
        with self.lock:
            camera_on = self.camera_on()
            spell = self.speller.view(config.MAX_SENTENCE_WORDS)
            if self.mode == "spell":
                status, level = spell_status(camera_on, self.translating,
                                             self.letters_model is not None, self.hands, spell)
            else:
                status, level = gesture_status(camera_on, self.translating, self.demo,
                                               self.current, self.confidence,
                                               self.window_fill, self.hands, self.threshold)
            english, malayalam = self.lines()
            signed, signed_ml, _ = self.raw_lines()
            last = self.history[-1] if self.history else None
            return {
                "demo": self.demo,
                "mode": self.mode,
                "can_spell": self.letters_model is not None,
                "letters_language": self.letters_language,
                "letter_languages": [lang for lang, (m, _) in self.letter_models.items()
                                     if m is not None],
                "can_words": self.model is not None,
                "spell": spell,
                "spell_debug": self.spell_debug,
                "camera_on": camera_on,
                "translating": self.translating,
                "status": status,
                "status_level": level,
                "hands": self.hands,
                "fps": round(self.fps, 1),
                "delay_ms": round(self.delay_ms),
                "process_ms": round(self.process_ms),
                "error": self.error,
                "english": english,
                "malayalam": malayalam,
                "signed": signed,                        # the raw words, before the LLM
                "signed_ml": signed_ml,
                "llm": self.refiner.status(),
                "last": last,
                "speech": bool(getattr(self.speaker, "enabled", False)),
                "history": list(self.history),
                "recording": self._recording_view(),
                "record_message": self.record_message,
                "can_undo": bool(self.saved_this_session),
                "session_active": self.session is not None and self.session["ended"] is None,
                "session_id": self.session["id"] if self.session is not None else None,
                "session_name": self.session["name"] if self.session is not None else None,
                "sample_target": config.DEFAULT_NUM_SEQUENCES,
                "samples": [{"label": label, "en": entry["en"], "ml": entry["ml"],
                             **self.sample_counts[label]}
                            for label, entry in self.translator.mapping.items()],
                # letters for train_letters.py (only when the letters model exists)
                "letter_samples": [{"label": config.LETTER_SIGN_PREFIX + letter,
                                    "en": f"Letter {letter}", "ml": "",
                                    **self.letter_counts[letter]}
                                   for letter in self.letter_labels],
                # Malayalam letters for train_letters.py --language malayalam
                "ml_letter_samples": [{"label": config.MALAYALAM_LETTER_SIGN_PREFIX + letter,
                                       "en": f"Malayalam letter {letter}",
                                       "ml": self.ml_symbols.symbol(letter),
                                       **self.ml_letter_counts[letter]}
                                      for letter in self.ml_letter_labels],
            }

    def _recording_view(self):
        """The recording in progress for the page (call with the lock held), or None."""
        rec = self.rec
        if rec is None:
            return None
        left = 0.0
        if rec["phase"] == "countdown":
            left = config.COUNTDOWN_FIRST if rec["until"] is None else max(
                0.0, rec["until"] - time.perf_counter())
        _, english, malayalam = self._record_target(rec["sign"])
        return {"sign": rec["sign"], "en": english, "ml": malayalam,
                "target": rec["target"], "done": rec["done"], "phase": rec["phase"],
                "seconds_left": round(left, 1), "frames": len(rec["frames"]),
                "seq_len": config.SEQ_LEN}

    def signs(self):
        """The vocabulary (label, English, Malayalam) for the About page."""
        return [{"label": label, "en": entry["en"], "ml": entry["ml"]}
                for label, entry in self.translator.mapping.items()
                if label != config.IDLE_LABEL]

    # ---------------------------------------------------------------- actions from the page
    def add_sign(self, label, confidence=None):
        """
        Add one recognised sign to the sentence and the history.

        Args:
            label: sign label, e.g. "water".
            confidence: model probability, or None for demo data.
        Must be called with self.lock held.
        """
        english, malayalam = self.translator.translate(label)
        self.sentence.add(english, malayalam)
        self.last_label = label
        self._remember({
            "time": datetime.now().isoformat(timespec="seconds"),
            "label": label, "en": english, "ml": malayalam,
            "confidence": None if confidence is None else round(float(confidence), 3),
            "demo": confidence is None,
        })

    def _remember(self, entry):
        """
        Put one translation in the history and, while a session is being
        recorded, in the session too, with the second it happened (lock held).
        """
        self.history.append(entry)
        s = self.session
        if s is not None and s["ended"] is None:
            item = {k: entry[k] for k in ("label", "en", "ml", "confidence", "demo")}
            item["lang"] = entry.get("lang", ENGLISH)    # language of the signed word
            item["t"] = round(time.time() - s["t0"], 2)
            s["items"].append(item)

    def add_word(self, word, confidence):
        """
        Spell mode: put one finished word in the history (lock held).

        Args:
            word: the spelled word, e.g. "HELLO" (Malayalam letters: the
                Malayalam script, e.g. "കാല"; it must be the word the speller
                finished last, its Latin spelling becomes the English text).
            confidence: the word's confidence = its least sure letter (float).
        """
        self.last_label = word
        if self.spelling_malayalam():
            english, malayalam = self.speller.roman_words()[-1], word
        else:
            english, malayalam = word, malayalam_for(word, self.translator.mapping)
        self._remember({
            "time": datetime.now().isoformat(timespec="seconds"),
            "label": word, "en": english, "ml": malayalam,
            "confidence": round(float(confidence), 3), "demo": False,
            "lang": self.llm_language(),
        })

    def set_mode(self, mode):
        """
        Switch between "words" (LSTM signs) and "spell" (letters A-Z, 1-9).

        Raises:
            ValueError for any other mode name.
        """
        if mode not in ("words", "spell"):
            raise ValueError(f"Unknown mode: {mode!r} (use 'words' or 'spell')")
        with self.lock:
            self.mode = mode
            self.demo = self._is_demo()
            self.smoother.reset()
            self.window_fill = 0
            self.current, self.confidence = None, 0.0

    def set_letters_language(self, language):
        """
        Spell mode: switch between English letters (A-Z, 1-9) and Malayalam
        letters. A word still being spelled is finished first (it goes to the
        history); the new letters start with empty text.

        Raises:
            ValueError for an unknown language or one without a trained model.
        """
        if language not in self.letter_models:
            raise ValueError(f"Unknown letters language: {language!r} (use 'english' or 'malayalam')")
        if self.letter_models[language][0] is None:
            option = " --language malayalam" if language == "malayalam" else ""
            raise ValueError(f"No {language} letters model. Train it with "
                             f"src/train_letters.py{option} and restart the server.")
        with self.lock:
            if language == self.letters_language:
                return
            word = self.speller.finish_word()
            if word and self.mode == "spell":
                self.add_word(word, self.speller.last_word_confidence)
            self._use_letters(language)
            self.demo = self._is_demo()

    def spell_space(self):
        """Spell mode: finish the word now (like waiting with hands down)."""
        with self.lock:
            word = self.speller.finish_word()
            if word:
                self.add_word(word, self.speller.last_word_confidence)

    def spell_backspace(self):
        """Spell mode: delete the last letter."""
        with self.lock:
            self.speller.backspace()

    def spell_repeat(self):
        """Spell mode: add the last letter again ("Repeat letter" button)."""
        with self.lock:
            self.speller.repeat_letter()

    def spell_frame(self, features, hands, now):
        """
        Spell mode: one camera frame (called by the live loop, lock held).

        Args:
            features: (NUM_FEATURES,) landmark vector.
            hands: number of hands in the frame.
            now: time of the frame (seconds).
        """
        probs = None
        if hands and self.letters_model is not None:
            probs = self.letters_model.predict_on_batch(features[np.newaxis])[0]  # ~1 ms
        self.spell_debug = letter_debug(features, probs, self.speller.labels)
        word = self.speller.update(probs, now)
        self.current, self.confidence = self.speller.letter, self.speller.confidence
        if word:
            self.add_word(word, self.speller.last_word_confidence)

    # ---------------------------------------------------------------- session recording
    def start_session(self, name):
        """
        Start a new, named translation session (the page calls this after
        asking for the name, when its video recorder starts). It starts
        FRESH: the sentence and the spelled text are cleared, so nothing of
        the previous session continues, and translation is switched on.
        An unfinished earlier session is dropped.

        Args:
            name: the name the user typed (checked by recordings.clean_name).
        Returns:
            the new session id, e.g. "20261215-163012".
        Raises:
            ValueError for an empty or too long name.
        """
        name = recordings.clean_name(name)
        with self.lock:
            sid = recordings.new_id(self.recordings_dir)
            self.session = {"id": sid, "name": name,
                            "started": datetime.now().isoformat(timespec="seconds"),
                            "t0": time.time(), "ended": None, "mode": self.mode,
                            "items": [], "thumb_jpeg": None}
            # a clean start: no text from the previous session
            self.sentence.clear()
            self.speller.reset()
            self.smoother.reset()
            self.last_label = None
            self.current, self.confidence = None, 0.0
            self.window_fill = 0
            self.translating = True
            return sid

    def _end_session(self):
        """
        End the session in progress (lock held): a word still being spelled
        is finished first, so it belongs to this session, then the session is
        marked as ended. The page uploads its video next (finish_session).
        """
        if self.mode == "spell":
            word = self.speller.finish_word()
            if word:
                self.add_word(word, self.speller.last_word_confidence)
        s = self.session
        if s is not None and s["ended"] is None:
            s["ended"] = time.time()
            if s["thumb_jpeg"] is None:
                s["thumb_jpeg"] = self.jpeg

    def session_id(self):
        """Id of the session being recorded, or None."""
        with self.lock:
            return self.session["id"] if self.session is not None else None

    def finish_session(self, session_id, video_path, extension):
        """
        Save the session with its uploaded video (src/recordings.py).

        Args:
            session_id: the id the upload belongs to (must be the current session).
            video_path: the uploaded video file (moved into the recordings folder).
            extension: "webm" or "mp4".
        Returns:
            the saved metadata dict.
        Raises:
            ValueError if that session is not the one in progress.
        """
        with self.lock:
            s = self.session
            if s is None or s["id"] != session_id:
                raise ValueError("No recording with that id is in progress.")
            self.session = None
            if s["ended"] is None:                 # camera still on (or it was lost)
                s["ended"] = time.time()
            if s["thumb_jpeg"] is None:
                s["thumb_jpeg"] = self.jpeg        # shorter than 1 s: the last frame
            s["duration"] = s["ended"] - s["t0"]
        # The whole translation as one sentence in both languages (waits for
        # the LLM; None if it is off, and then the raw words are saved).
        # Only Malayalam spelling -> send the Malayalam script, else English.
        items = s["items"]
        if items and all(item.get("lang") == MALAYALAM for item in items):
            s["sentence"] = self.refiner.refine_now([i["ml"] for i in items], MALAYALAM)
        else:
            s["sentence"] = self.refiner.refine_now([i["en"] for i in items], ENGLISH)
        return recordings.save_session(self.recordings_dir, s, video_path, extension)

    def discard_session(self):
        """Forget the session in progress without saving (e.g. empty video)."""
        with self.lock:
            self.session = None

    def list_recordings(self):
        """All saved sessions, newest first (for /api/recordings)."""
        return recordings.list_sessions(self.recordings_dir)

    def delete_recording(self, session_id):
        """Delete one saved session; ValueError for a bad id."""
        return recordings.delete_session(self.recordings_dir, session_id)

    def simulate(self):
        """
        Demo mode only: add the next sample sign (clearly marked as demo data).
        Words mode only: Spell mode shows the spelled text, not this sentence.
        """
        with self.lock:
            if self.demo and self.mode == "words":
                self.add_sign(next(self._demo_cycle))

    def clear(self):
        """Empty the sentence (the history is kept)."""
        with self.lock:
            self.sentence.clear()
            self.speller.reset()
            self.smoother.reset()
            self.last_label = None

    def clear_history(self):
        """Empty the session history."""
        with self.lock:
            self.history.clear()

    def reset(self):
        """Clear the sentence and the history."""
        self.clear()
        self.clear_history()

    # ---------------------------------------------------------------- Record page
    def _count_samples(self):
        """Recount the saved samples of every sign and every letter."""
        self.sample_counts = count_samples(self.data_dir, self.translator.mapping)
        self.letter_counts = count_samples(self.letters_dir, self.letter_labels)
        self.ml_letter_counts = count_samples(self.ml_letters_dir, self.ml_letter_labels)

    def _record_target(self, sign):
        """
        Where a Record-page sign is saved and how it is shown.

        Args:
            sign: a signs.json label ("hello"), a letter ("letter:C") or a
                Malayalam letter ("letter_ml:Ka").
        Returns:
            (folder Path, English name, Malayalam name), or None if unknown.
        """
        ml_prefix = config.MALAYALAM_LETTER_SIGN_PREFIX
        if isinstance(sign, str) and sign.startswith(ml_prefix):
            letter = sign[len(ml_prefix):]
            if letter in self.ml_letter_labels:
                return (self.ml_letters_dir / letter, f"Malayalam letter {letter}",
                        self.ml_symbols.symbol(letter))
            return None
        prefix = config.LETTER_SIGN_PREFIX
        if isinstance(sign, str) and sign.startswith(prefix):
            letter = sign[len(prefix):]
            if letter in self.letter_labels:
                return self.letters_dir / letter, f"Letter {letter}", ""
            return None
        if sign in self.translator.mapping:
            english, malayalam = self.translator.translate(sign)
            return self.data_dir / sign, english, malayalam
        return None

    def start_recording(self, sign, count):
        """
        Begin recording `count` samples of one sign. The live loop then runs
        a countdown, records SEQ_LEN frames, saves them, and repeats
        (see record_frame). The camera is started by the caller.

        Args:
            sign: label from signs.json (including the idle "nothing" class),
                or a letter of the letters model as "letter:C" (saved for
                train_letters.py; hold the letter still while it records).
            count: how many samples to record (1-200).
        Raises:
            ValueError for an unknown sign or a bad count.
        """
        if self._record_target(sign) is None:
            raise ValueError(f"Unknown sign: {sign!r}")
        try:
            count = int(count)
        except (TypeError, ValueError):
            raise ValueError("The number of samples must be a whole number.") from None
        if not 1 <= count <= 200:
            raise ValueError("The number of samples must be between 1 and 200.")
        with self.lock:
            self.rec = {"sign": sign, "target": count, "done": 0, "phase": "countdown",
                        "until": None,          # set when the first camera frame arrives
                        "frames": []}
            self.record_message = ""

    def stop_recording(self):
        """Stop recording (samples already saved are kept)."""
        with self.lock:
            if self.rec is not None:
                self.record_message = (f"Stopped. {self.rec['done']} sample(s) of "
                                       f"{self.rec['sign']} saved.")
            self.rec = None

    def undo_last_sample(self):
        """
        Delete the newest sample saved from this page in this session.

        Returns:
            True if a file was deleted, False if there was nothing to undo.
        """
        with self.lock:
            while self.saved_this_session:
                path = self.saved_this_session.pop()
                if path.exists():
                    path.unlink()
                    self._count_samples()
                    if self.rec is not None and self._record_target(self.rec["sign"])[0] == path.parent:
                        self.rec["done"] = max(0, self.rec["done"] - 1)
                    self.record_message = f"Deleted {path.parent.name}/{path.name}."
                    return True
            return False

    def record_frame(self, features, now):
        """
        One step of the recording, called by the live loop for every frame
        while a recording is in progress (with the lock held).

        Countdown -> record SEQ_LEN frames -> check -> save -> countdown ...
        The rules are the same as src/collect_data.py: a real sign must show
        hands in at least MIN_HAND_COVERAGE of the frames (the 'nothing' class
        may not), and files are numbered after the highest existing one, so
        nothing is ever overwritten.

        Args:
            features: (NUM_FEATURES,) landmark vector of this frame.
            now: time.perf_counter() of this frame.
        """
        rec = self.rec
        if rec is None:
            return
        if rec["phase"] == "countdown":
            if rec["until"] is None:                     # first frame: start the countdown now
                rec["until"] = now + config.COUNTDOWN_FIRST
            if now >= rec["until"]:
                rec["phase"], rec["frames"] = "recording", []
            return

        rec["frames"].append(features)
        if len(rec["frames"]) < config.SEQ_LEN:
            return

        sign = rec["sign"]
        sequence = np.array(rec["frames"], dtype=np.float32)    # (SEQ_LEN, NUM_FEATURES)
        rec["frames"] = []
        coverage = hand_coverage(sequence)
        if sign != config.IDLE_LABEL and coverage < config.MIN_HAND_COVERAGE:
            self.record_message = (f"Not saved: hands were visible in only {coverage:.0%} "
                                   "of the frames. Keep both hands in view and try again.")
        else:
            sign_dir = self._record_target(sign)[0]
            sign_dir.mkdir(parents=True, exist_ok=True)
            path = sign_dir / f"{next_sample_index(sign_dir)}.npy"
            np.save(path, sequence)
            self.saved_this_session.append(path)
            self._count_samples()
            rec["done"] += 1
            self.record_message = f"Saved {sign} sample {rec['done']}/{rec['target']} ({path.name})."

        if rec["done"] >= rec["target"]:
            self.record_message += f" Finished {sign}."
            self.rec = None
        else:
            rec["phase"], rec["until"] = "countdown", now + config.COUNTDOWN_BETWEEN

    def set_translating(self, on):
        """
        Switch recognition on or off (the camera keeps running). Switching it
        off (Stop Translation) also ends the session being recorded.
        """
        with self.lock:
            if not on:
                self._end_session()
            self.translating = bool(on)
            self.smoother.reset()
            self.window_fill = 0
            self.current, self.confidence = None, 0.0

    def speak(self):
        """Speak the current sentence with the offline Windows voice."""
        with self.lock:
            english, malayalam = self.lines()
        return self.speaker.say(english, malayalam)

    # ---------------------------------------------------------------- webcam
    def start_camera(self):
        """Start the webcam thread (does nothing if it is already running)."""
        if self.camera_on():
            return
        self._stop.clear()
        self.error = ""
        self._thread = threading.Thread(target=self._camera_loop, daemon=True)
        self._thread.start()

    def stop_camera(self):
        """
        Stop the webcam thread and free the webcam. The session being
        recorded ends (see _end_session) and translation switches off, so the
        next start is a new, named session.
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._thread = None
        with self.lock:
            self._end_session()
            self.translating = False             # the next start asks for a new name
        with self.new_frame:
            self.jpeg = None
            self.new_frame.notify_all()          # lets waiting frame requests finish

    def _camera_loop(self):
        """
        The live loop (runs in its own thread), the same steps as app.py:
        take the NEWEST camera frame, mirror it, find the hands, draw the
        skeleton ON THAT SAME FRAME (so it always sits exactly on the hand),
        run the model on the last SEQ_LEN frames, and publish the frame.
        LatestFrameReader makes sure we never work on an old, queued frame.
        """
        import cv2
        from src.landmarks import LandmarkExtractor

        cap = cv2.VideoCapture(self.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        if not cap.isOpened():
            self.error = ("Could not open the webcam. Is another app using it? "
                          "Try --camera 1.")
            return

        reader = LatestFrameReader(cap)
        window = deque(maxlen=config.SEQ_LEN)    # sliding window of the last 30 frames
        rate = RateMeter()
        frame_no, last_id = 0, 0
        spelled_last_frame = False               # did the previous frame go to the speller?
        try:
            with LandmarkExtractor() as extractor:
                while not self._stop.is_set():
                    got = reader.latest(last_id)
                    if got is None:
                        if not reader.ok:
                            self.error = "Lost the webcam feed."
                            break
                        continue                          # no new frame yet: ask again
                    last_id, frame, captured_at = got
                    frame = cv2.flip(frame, 1)            # mirror view (a new copy)

                    started = time.perf_counter()
                    features, results = extractor.process(frame)
                    process_ms = (time.perf_counter() - started) * 1000
                    extractor.draw(frame, results)        # skeleton of THIS frame
                    frame_no += 1

                    with self.lock:
                        self.hands = LandmarkExtractor.hands_detected(features)
                        spelling = (self.rec is None and self.translating
                                    and self.mode == "spell")
                        if spelling and not spelled_last_frame:
                            # Spelling (re)starts after a pause, a recording, a
                            # mode switch or a camera restart: old timers must not
                            # add a letter or end the word by themselves.
                            self.speller.interrupt()
                        spelled_last_frame = spelling
                        if self.rec is not None:
                            # Record page: save training samples, don't translate
                            window.clear()
                            self.record_frame(features, captured_at)
                        elif not self.translating:
                            window.clear()                # don't predict from stale frames
                        elif spelling:
                            window.clear()                # letters use one frame, not 30
                            self.spell_frame(features, self.hands, captured_at)
                        else:
                            window.append(features)
                        self.window_fill = len(window)
                        if (self.model is not None and len(window) == config.SEQ_LEN
                                and frame_no % config.PREDICT_EVERY == 0):
                            batch = np.array(window, dtype=np.float32)[np.newaxis]
                            probs = self.model.predict_on_batch(batch)[0]   # fast; see CLAUDE.md
                            accepted, self.current, self.confidence = self.smoother.update(probs)
                            if accepted:
                                self.add_sign(accepted, self.confidence)

                    ok, buf = cv2.imencode(".jpg", frame,
                                           [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
                    jpeg = buf.tobytes() if ok else None
                    if ok:
                        with self.new_frame:
                            self.jpeg = jpeg
                            self.frame_id += 1
                            self.new_frame.notify_all()
                    delay_ms = (time.perf_counter() - captured_at) * 1000
                    with self.lock:                       # smoothed numbers for the page
                        s = self.session                  # the history picture of a recording
                        if (jpeg is not None and s is not None and s["ended"] is None
                                and s["thumb_jpeg"] is None
                                and time.time() - s["t0"] >= config.THUMBNAIL_AFTER_SECONDS):
                            s["thumb_jpeg"] = jpeg
                        self.fps = rate.tick()
                        self.delay_ms = 0.9 * self.delay_ms + 0.1 * delay_ms
                        self.process_ms = 0.9 * self.process_ms + 0.1 * process_ms
        finally:
            reader.stop()
            cap.release()
            with self.lock:
                self.hands, self.window_fill = 0, 0
                self.current, self.confidence = None, 0.0
                self.fps = self.delay_ms = self.process_ms = 0.0
                if self.rec is not None:
                    self.record_message = "Recording stopped because the camera turned off."
                    self.rec = None

    def wait_for_frame(self, after, timeout=1.0):
        """
        Wait for a frame newer than the one the page already has.

        Args:
            after: frame_id the page showed last (0 = none yet).
            timeout: seconds to wait at most.
        Returns:
            (frame_id, jpeg_bytes) of the NEWEST frame, or None if the camera
            is off or no new frame came in time. Old frames are simply skipped,
            so a slow browser never falls behind the live picture.
        """
        with self.new_frame:
            self.new_frame.wait_for(
                lambda: self.jpeg is None or self.frame_id > after, timeout)
            if self.jpeg is None or self.frame_id <= after:
                return None
            return self.frame_id, self.jpeg


# ======================================================================
# The web server
# ======================================================================

# Files outside web/ that the page may load (the Malayalam font)
EXTRA_FILES = {"/fonts/NotoSansMalayalam-Regular.ttf": config.MALAYALAM_FONT}

CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml",
                 ".png": "image/png", ".ttf": "font/ttf", ".ico": "image/x-icon",
                 ".jpg": "image/jpeg", ".webm": "video/webm", ".mp4": "video/mp4"}

def static_path(url_path, web_dir=config.WEB_DIR):
    """
    Map a URL path to a file the server is allowed to send.

    Args:
        url_path: e.g. "/", "/style.css".
        web_dir: folder holding the page.
    Returns:
        Path of the file, or None if it doesn't exist or lies outside web_dir
        (so "/../config.py" can never be downloaded).
    """
    if url_path in EXTRA_FILES:
        return EXTRA_FILES[url_path]
    if url_path in ("", "/"):
        url_path = "/index.html"
    web_dir = Path(web_dir).resolve()
    path = (web_dir / url_path.lstrip("/")).resolve()
    if not path.is_relative_to(web_dir) or not path.is_file():
        return None
    return path


def make_handler(engine, web_dir=config.WEB_DIR):
    """
    Build the request handler class for one engine.

    Args:
        engine: the Engine the page controls.
        web_dir: folder holding index.html, style.css and app.js.
    Returns:
        a BaseHTTPRequestHandler subclass for ThreadingHTTPServer.
    """

    def start_recording(body):
        """Record page: check the request, then make sure the camera is on."""
        engine.start_recording(body.get("sign"),
                               body.get("count", config.DEFAULT_NUM_SEQUENCES))
        engine.start_camera()

    # POST /api/<name> -> what to do. Each gets the JSON body (a dict; {} if none).
    actions = {
        "camera/start": lambda body: engine.start_camera(),
        "camera/stop": lambda body: engine.stop_camera(),
        "translate/start": lambda body: engine.set_translating(True),
        "translate/stop": lambda body: engine.set_translating(False),
        "clear": lambda body: engine.clear(),
        "history/clear": lambda body: engine.clear_history(),
        "reset": lambda body: engine.reset(),
        "simulate": lambda body: engine.simulate(),
        "speak": lambda body: engine.speak(),
        "record/start": start_recording,
        "record/stop": lambda body: engine.stop_recording(),
        "record/undo": lambda body: engine.undo_last_sample(),
        "mode": lambda body: engine.set_mode(body.get("mode")),
        "letters": lambda body: engine.set_letters_language(body.get("language")),
        "spell/space": lambda body: engine.spell_space(),
        "spell/backspace": lambda body: engine.spell_backspace(),
        "spell/repeat": lambda body: engine.spell_repeat(),
        "session/start": lambda body: engine.start_session(body.get("name")),
        "recordings/delete": lambda body: engine.delete_recording(body.get("id")),
    }

    class Handler(BaseHTTPRequestHandler):
        """Answers the browser's requests."""

        # HTTP/1.1 keeps one connection open for many requests (no new TCP
        # connection for every video frame). Every response sets Content-Length.
        protocol_version = "HTTP/1.1"
        # Send small packets immediately. Without this, Windows holds the JPEG
        # back for ~40 ms waiting for an acknowledgement ("Nagle's algorithm"),
        # which cut the video from 30 to ~18 frames per second.
        disable_nagle_algorithm = True

        def log_message(self, *args):
            """Keep the console quiet (the page polls several times a second)."""

        def send_body(self, code, body, content_type):
            """Send a complete response with the given bytes."""
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, data, code=200):
            """Send a dict as JSON (Malayalam kept as real letters)."""
            self.send_body(code, json.dumps(data, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8")

        def do_GET(self):
            """Page files, the current state, the vocabulary, or a video frame."""
            url = urlparse(self.path)
            path = url.path
            if path == "/api/state":
                return self.send_json(engine.snapshot())
            if path == "/api/signs":
                return self.send_json(engine.signs())
            if path == "/frame.jpg":
                return self.send_frame(url.query)
            if path == "/api/recordings":
                return self.send_json(engine.list_recordings())
            if path.startswith("/recordings/"):
                file = recordings.recording_file(engine.recordings_dir,
                                                 path.removeprefix("/recordings/"))
                if file is None:
                    return self.send_body(404, b"Not found", "text/plain")
                return self.send_file(file)
            file = static_path(path, web_dir)
            if file is None:
                return self.send_body(404, b"Not found", "text/plain")
            ctype = CONTENT_TYPES.get(file.suffix, "application/octet-stream")
            self.send_body(200, file.read_bytes(), ctype)

        def other_site(self):
            """True if the request comes from another website's page (Origin check)."""
            origin = self.headers.get("Origin")
            return bool(origin) and urlparse(origin).netloc != self.headers.get("Host", "")

        def refuse(self, code, message, length=0):
            """
            Answer an upload with an error. The uploaded bytes are read and
            thrown away first (in pieces): if the server answered and closed
            while the browser was still sending, Windows may abort the
            connection and the page would never see the reason. Only an upload
            over the size limit is not read; that connection is just closed.
            """
            too_big = length > config.MAX_RECORDING_MB * 1024 * 1024
            left = 0 if too_big else max(length, 0)
            while left > 0:
                chunk = self.rfile.read(min(left, 1024 * 1024))
                if not chunk:
                    break                             # the browser went away
                left -= len(chunk)
            if too_big or left > 0:
                self.close_connection = True          # unread bytes must not look like a new request
            self.send_json({"error": message}, code)

        def receive_recording(self):
            """
            POST /api/session/stop: the page's video of the session (raw bytes,
            Content-Type video/webm or video/mp4, header X-Session-Id). It is
            streamed to disk in pieces (never held in memory), then saved with
            the session's translations.
            """
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self.close_connection = True
                return self.send_json({"error": "Bad Content-Length."}, 400)
            if self.other_site():
                return self.refuse(403, "forbidden", length)
            sid = self.headers.get("X-Session-Id", "")
            if sid != engine.session_id():
                return self.refuse(400, "No recording with that id is in progress.", length)
            if length <= 0:
                engine.discard_session()
                return self.refuse(400, "The recording is empty, so nothing was saved.")
            if length > config.MAX_RECORDING_MB * 1024 * 1024:
                engine.discard_session()
                return self.refuse(413, f"The recording is over {config.MAX_RECORDING_MB} MB.", length)
            try:
                extension = recordings.video_extension(self.headers.get("Content-Type"))
            except ValueError as err:
                engine.discard_session()
                return self.refuse(400, str(err), length)
            if not recordings.free_space_ok(engine.recordings_dir, length):
                engine.discard_session()
                return self.refuse(507, "Not enough free disk space to save the recording.", length)

            part = engine.recordings_dir / f"{sid}.part"
            left = length
            try:
                with open(part, "wb") as f:
                    while left > 0:
                        chunk = self.rfile.read(min(left, 1024 * 1024))
                        if not chunk:
                            break                     # the browser went away
                        f.write(chunk)
                        left -= len(chunk)
                if left > 0:
                    part.unlink(missing_ok=True)
                    self.close_connection = True
                    return
                meta = engine.finish_session(sid, part, extension)
            except ValueError as err:                 # the session changed meanwhile
                part.unlink(missing_ok=True)
                return self.send_json({"error": str(err)}, 400)
            except OSError as err:
                part.unlink(missing_ok=True)
                return self.send_json({"error": f"Could not save the recording: {err}"}, 500)
            self.send_json({"ok": True, "recording": meta})

        def send_file(self, file):
            """
            Send a recording file. Supports "Range" requests, which the video
            player uses to jump to any moment of the video.
            """
            size = file.stat().st_size
            rng = recordings.parse_range(self.headers.get("Range"), size)
            if rng == "invalid":
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start, end = rng if rng else (0, size - 1)
            self.send_response(206 if rng else 200)
            self.send_header("Content-Type", CONTENT_TYPES.get(file.suffix, "application/octet-stream"))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(max(0, end - start + 1)))
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            left = end - start + 1
            try:
                with open(file, "rb") as f:
                    f.seek(start)
                    while left > 0:
                        chunk = f.read(min(left, 256 * 1024))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (ConnectionError, OSError):
                self.close_connection = True          # the player stopped reading: fine

        def do_POST(self):
            """Buttons on the page: start/stop camera, clear, speak, ..."""
            if urlparse(self.path).path == "/api/session/stop":
                return self.receive_recording()       # a video upload, not JSON
            # Only our own page may press the buttons: a browser always sends an
            # Origin header, so a POST from some other website is refused.
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)         # always read it, so the connection stays clean
            origin = self.headers.get("Origin")
            host = self.headers.get("Host", "")
            if origin and urlparse(origin).netloc != host:
                return self.send_json({"error": "forbidden"}, 403)
            name = urlparse(self.path).path.removeprefix("/api/")
            if name not in actions:
                return self.send_json({"error": "unknown action"}, 404)
            try:
                body = json.loads(raw) if raw else {}
                if not isinstance(body, dict):
                    raise ValueError("The request body must be a JSON object.")
                result = actions[name](body)
            except ValueError as err:             # bad input, e.g. an unknown sign
                return self.send_json({"error": str(err)}, 400)
            self.send_json({"ok": True, "result": result is not False,
                            "state": engine.snapshot()})

        def send_frame(self, query):
            """
            The newest webcam frame (JPEG) that is newer than ?after=<id>.
            The page asks again as soon as it has drawn a frame, so it always
            shows the live picture. 204 (no content) = camera off / no new frame yet.
            """
            try:
                after = int(parse_qs(query).get("after", ["0"])[0])
            except ValueError:
                after = 0
            frame = engine.wait_for_frame(after) if engine.camera_on() else None
            if frame is None:
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            frame_id, jpeg = frame
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Id", str(frame_id))
            self.end_headers()
            self.wfile.write(jpeg)

    return Handler


def make_server(engine, host=config.WEB_HOST, port=config.WEB_PORT, web_dir=config.WEB_DIR):
    """
    Create (but don't start) the web server.

    Args:
        engine: the Engine to expose.
        host, port: where to listen (port 0 = any free port, used by the tests).
        web_dir: folder holding the page.
    Returns:
        ThreadingHTTPServer; call .serve_forever() to run it.
    """
    server = ThreadingHTTPServer((host, port), make_handler(engine, web_dir))
    server.daemon_threads = True                  # open connections don't block quitting
    return server


def parse_args(argv=None):
    """Command-line options."""
    p = argparse.ArgumentParser(description="SignBridge: the ISL translator as a web page.")
    p.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    p.add_argument("--port", type=int, default=config.WEB_PORT)
    p.add_argument("--threshold", type=float, default=config.CONFIDENCE_THRESHOLD)
    p.add_argument("--stable", type=int, default=config.STABLE_PREDICTIONS)
    p.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    p.add_argument("--data-dir", type=Path, default=config.DATA_DIR,
                   help="where the Record page saves samples")
    p.add_argument("--letters-dir", type=Path, default=config.OWN_LETTERS_DIR,
                   help="where the Record page saves letter samples")
    p.add_argument("--ml-letters-dir", type=Path, default=config.MALAYALAM_OWN_LETTERS_DIR,
                   help="where the Record page saves Malayalam letter samples")
    p.add_argument("--recordings-dir", type=Path, default=config.RECORDINGS_DIR,
                   help="where session recordings are saved")
    p.add_argument("--no-browser", action="store_true", help="don't open the browser")
    p.add_argument("--no-llm", action="store_true",
                   help="don't use the LLM; show the raw words (see src/llm.py)")
    return p.parse_args(argv)


def main(argv=None):
    """Load the model, start the server and open the page."""
    args = parse_args(argv)
    if full_speed_on_windows():
        print("Windows power throttling is off for this program (full CPU speed).")
    from src.speech import Speaker
    from src.translator import Translator

    translator = Translator()
    print("Loading the model ...")
    model, labels = load_model(args.models_dir)
    translator.check_labels(labels)
    if model is None:
        print(f"No trained model in {args.models_dir} -> demo mode (no recognition).")

    letters_model, letter_labels = load_letters_model(args.models_dir)
    if letters_model is not None:
        print(f"Letters model loaded ({len(letter_labels)} letters/digits): Spell mode available.")
    ml_letters_model, ml_letter_labels = load_letters_model(args.models_dir, "malayalam")
    if ml_letters_model is not None:
        print(f"Malayalam letters model loaded ({len(ml_letter_labels)} letters): "
              "Spell mode can use Malayalam letters.")
    refiner = SentenceRefiner(enabled=config.LLM_ENABLED and not args.no_llm)
    print(f"LLM ({config.LLM_MODEL}): {refiner.start()}")
    engine = Engine(model, labels, translator, Speaker(), camera_index=args.camera,
                    threshold=args.threshold, stable=args.stable, data_dir=args.data_dir,
                    letters_model=letters_model, letter_labels=letter_labels,
                    letters_dir=args.letters_dir,
                    recordings_dir=args.recordings_dir, refiner=refiner,
                    ml_letters_model=ml_letters_model, ml_letter_labels=ml_letter_labels,
                    ml_letters_dir=args.ml_letters_dir)
    server = make_server(engine, port=args.port)
    url = f"http://localhost:{server.server_address[1]}"
    print(f"SignBridge is running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping ...")
    finally:
        engine.stop_camera()
        server.server_close()


if __name__ == "__main__":
    main()
