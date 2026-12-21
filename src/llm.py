"""
Language stage: turn the recognised words into one natural English sentence.

Pipeline position:
    Capture -> Landmarks -> Recognition -> Mapping -> [Language (LLM)] -> Display

Why: the models only give raw words. Signs come in ISL order without
"is / the / a" ("WATER WHERE"), and fingerspelled words can have a wrong
letter ("WATR"). A local LLM (Gemma 4 E4B, run by Ollama on this computer, so
it stays offline) fixes the spelling and writes a proper sentence:

    ["HELO", "MY", "NAM", "ABEL"]  ->  "Hello, my name is Abel."
    ["Water", "Where"]            ->  "Where is the water?"

The LLM is NOT trained; it is used as it is, with the instructions in
SYSTEM_PROMPT. English only for now (Malayalam still comes from signs.json).

If Ollama is not running, or the model is not downloaded, nothing breaks:
the page simply shows the raw words, exactly as before.

Setup (once):  install Ollama, then   ollama pull gemma4:e4b
"""

import json
import re
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


# The instructions sent with every request. Short examples ("few-shot")
# show the model exactly what we want back.
SYSTEM_PROMPT = """You turn the output of an Indian Sign Language (ISL) recogniser into English.

You get a list of words in the order they were signed. Rules:
1. ISL word order differs from English (often the verb or question word comes last) and has no "is", "the", "a". Reorder the words and add only small grammar words (is, are, the, a, to, my, I, you) to make one natural English sentence.
2. Some words were fingerspelled letter by letter and may have a wrong, missing or extra letter. Correct them to the closest real English word. A word that looks like a name stays a name.
3. Do not add any new meaning, facts or words that were not signed.
4. Keep who does what: "SORRY LATE ME" means "I am sorry I am late", not "you are late".
5. Reply with the sentence only: no quotes, no explanation.

Examples:
WATER WHERE -> Where is the water?
HELO MY NAM ABEL -> Hello, my name is Abel.
ME DOCTOR NEED -> I need a doctor.
THANK YOU HELP -> Thank you for the help.
YOU NAME WHAT -> What is your name?"""

# A single word needs no sentence, only its spelling fixed. A separate, very
# simple instruction stops the model from turning "WATR" into a question.
WORD_PROMPT = """Fix the spelling of this English word, which was fingerspelled in sign language and may have a wrong, missing or extra letter. If it looks like a name, keep it. Reply with the word only."""


def system_prompt(words):
    """
    The instructions for one request.

    Args:
        words: recognised words in signing order.
    Returns:
        WORD_PROMPT for a single word, else SYSTEM_PROMPT.
    """
    return WORD_PROMPT if len(words) == 1 else SYSTEM_PROMPT


def build_prompt(words):
    """
    The user message for one request.

    Args:
        words: recognised words in signing order, e.g. ["Water", "Where"].
    Returns:
        str, e.g. "WATER WHERE ->" (upper case, like the examples), or just
        the word for a single word.
    """
    text = " ".join(w.upper() for w in words)
    return text if len(words) == 1 else text + " ->"


def clean_reply(text, words):
    """
    Make the model's answer safe to show, or reject it.

    Removes thinking tags, quotes and "Sentence:"-style prefixes, and keeps
    only the first line. An answer much longer than the input is rejected,
    because the model has probably added things that were not signed.

    Args:
        text: raw answer from the model.
        words: the words that were sent (to judge the length).
    Returns:
        the cleaned sentence (str), or None if it is empty or too long.
    """
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    sentence = lines[0]
    sentence = re.sub(r"^(sentence|english|answer|output)\s*:\s*", "", sentence, flags=re.I)
    sentence = sentence.split("->")[-1].strip()            # model echoed "WORDS -> sentence"
    sentence = sentence.strip("\"'`“”‘’ ").strip()
    if not sentence:
        return None
    # A few grammar words may be added, but not a whole story.
    if len(sentence.split()) > 2 * len(words) + config.LLM_EXTRA_WORDS:
        return None
    return sentence


class OllamaClient:
    """Talks to the Ollama server on this computer (plain HTTP, no extra library)."""

    def __init__(self, model=config.LLM_MODEL, url=config.OLLAMA_URL,
                 timeout=config.LLM_TIMEOUT_SECONDS):
        """
        Args:
            model: Ollama model name, e.g. "gemma4:e4b".
            url: Ollama server address (local only).
            timeout: seconds to wait for one answer.
        """
        self.model = model
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _post(self, path, body, timeout):
        """POST JSON to Ollama and return the decoded JSON answer."""
        request = urllib.request.Request(
            self.url + path, data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def check(self):
        """
        Is Ollama running and is our model downloaded?

        Returns:
            (ok, message): ok is True when the model can be used; message
            says what to do otherwise.
        """
        try:
            request = urllib.request.Request(self.url + "/api/tags")
            with urllib.request.urlopen(request, timeout=3) as response:
                names = [m["name"] for m in json.loads(response.read())["models"]]
        except (OSError, ValueError, KeyError):
            return False, f"Ollama is not running ({self.url}). Start the Ollama app."
        wanted = self.model if ":" in self.model else self.model + ":latest"
        if wanted not in names:
            return False, f"Model {self.model} is not downloaded. Run: ollama pull {self.model}"
        return True, f"{self.model} ready"

    def warm_up(self):
        """Load the model into memory now, so the first sentence is not slow."""
        self._post("/api/generate", {"model": self.model,
                                     "keep_alive": config.LLM_KEEP_ALIVE}, self.timeout)

    def generate(self, words):
        """
        Ask the model for the sentence.

        Args:
            words: recognised words in signing order.
        Returns:
            the model's raw answer (str).
        Raises:
            OSError / ValueError when Ollama cannot be reached or answers badly.
        """
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt(words)},
                         {"role": "user", "content": build_prompt(words)}],
            "stream": False,
            "think": False,                       # no "thinking" step: faster answers
            "keep_alive": config.LLM_KEEP_ALIVE,  # keep the model loaded between sentences
            "options": {"temperature": config.LLM_TEMPERATURE,
                        "num_predict": config.LLM_MAX_TOKENS},
        }
        return self._post("/api/chat", body, self.timeout)["message"]["content"]


class SentenceRefiner:
    """
    Runs the LLM in a background thread, so the camera loop never waits.

    How it is used (by the website Engine and by app.py):
      * request(words) whenever the words may have changed. Cheap: it only
        notes the newest words. If the LLM is busy, only the NEWEST words are
        sent next; older ones are skipped.
      * result(words) gives the sentence for exactly these words, or None
        while it is not ready (then the caller shows the raw words).
    """

    def __init__(self, client=None, enabled=config.LLM_ENABLED):
        """
        Args:
            client: an OllamaClient (or a fake one in the tests). None = default.
            enabled: False switches the LLM off (raw words are shown).
        """
        self.client = client if client is not None else OllamaClient()
        self.enabled = enabled
        self.ready = False                 # set by start() after the check
        self.message = "LLM off" if not enabled else "Not started"
        self.busy = False
        self._cache = {}                   # (words) -> sentence, or None if rejected
        self._pending = None               # newest words waiting to be sent
        self._wake = threading.Condition()
        self._thread = None

    def start(self):
        """
        Check Ollama and start the background thread (call once at start-up).

        Returns:
            a short status message to print, e.g. "gemma4:e4b ready".
        """
        if not self.enabled:
            return self.message
        self.ready, self.message = self.client.check()
        if self.ready and self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self.message

    @staticmethod
    def _key(words):
        """Words -> a hashable key for the cache."""
        return tuple(w.strip() for w in words if w and w.strip())

    def request(self, words):
        """
        Ask for the sentence of these words (does not wait).

        Args:
            words: recognised words in signing order.
        """
        key = self._key(words)
        if not (self.ready and key) or key in self._cache:
            return
        with self._wake:
            self._pending = key
            self._wake.notify()

    def result(self, words):
        """
        The finished sentence for these words.

        Args:
            words: the same words that were passed to request().
        Returns:
            the sentence (str), or None when it is not ready, was rejected,
            or the LLM is off.
        """
        return self._cache.get(self._key(words))

    def refine_now(self, words):
        """
        Get the sentence and WAIT for it (used when a recording is saved).

        Args:
            words: recognised words in signing order.
        Returns:
            the sentence, or None if the LLM is off or failed.
        """
        key = self._key(words)
        if not (self.ready and key):
            return None
        if key not in self._cache:
            self._ask(key)
        return self._cache.get(key)

    def status(self):
        """
        Short status for the page.

        Returns:
            dict with model (str), state ("off", "unavailable", "busy",
            "ready") and message (str).
        """
        if not self.enabled:
            state = "off"
        elif not self.ready:
            state = "unavailable"
        else:
            state = "busy" if self.busy else "ready"
        return {"model": self.client.model, "state": state, "message": self.message}

    def _ask(self, key):
        """Send one request to the LLM and store the answer in the cache."""
        if len(self._cache) > config.LLM_CACHE_SIZE:      # keep memory small
            self._cache.clear()
        try:
            self._cache[key] = clean_reply(self.client.generate(list(key)), key)
        except (OSError, ValueError, KeyError) as error:   # Ollama stopped, timeout, bad answer
            self.message = f"LLM error: {error}"
            return
        self.message = f"{self.client.model} ready"

    def _run(self):
        """The background thread: load the model, then answer the newest request."""
        try:
            self.busy = True
            self.client.warm_up()
        except (OSError, ValueError, KeyError) as error:
            self.message = f"LLM error: {error}"
        finally:
            self.busy = False
        while True:
            with self._wake:
                while self._pending is None:
                    self._wake.wait()
                key, self._pending = self._pending, None
            if key in self._cache:
                continue
            self.busy = True
            try:
                self._ask(key)
            finally:
                self.busy = False
