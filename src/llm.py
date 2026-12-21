"""
Language stage: turn the recognised words into one natural sentence, in
English AND Malayalam.

Pipeline position:
    Capture -> Landmarks -> Recognition -> Mapping -> [Language (LLM)] -> Display

Why: the models only give raw words. Signs come in ISL order without
"is / the / a" ("WATER WHERE"), fingerspelled words can have a wrong letter
("WATR"), and Malayalam letters spelled one by one don't always join into a
correct word ("അമമ" instead of "അമ്മ"). A local LLM (Gemma 4 E4B, run by
Ollama on this computer, so it stays offline) fixes the spelling and writes
a proper sentence in both languages:

    English words  ["HELO", "MY", "NAM", "KEVIN"]
        -> {"en": "Hello, my name is Kevin.", "ml": "ഹലോ, എൻ്റെ പേര് കെവിൻ."}
    Malayalam spelling  ["വെളളം", "എവിടെ"]
        -> {"ml": "വെള്ളം എവിടെയാണ്?", "en": "Where is the water?"}

The LLM is NOT trained; it is used as it is, with the instructions in
PROMPTS. It must answer in JSON ({"en": ..., "ml": ...}); Ollama enforces
that with REPLY_FORMAT.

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

ENGLISH, MALAYALAM = "english", "malayalam"      # the language of the input words

# The instructions, one per input language. Short examples ("few-shot")
# show the model exactly what we want back.
PROMPTS = {
    ENGLISH: """You turn the output of an Indian Sign Language (ISL) recogniser into a sentence in English AND Malayalam.

You get English words in the order they were signed. Rules:
1. ISL word order differs from English (often the verb or question word comes last) and has no "is", "the", "a". Reorder the words and add only small grammar words to make one natural sentence.
2. Some words were fingerspelled letter by letter and may have a wrong, missing or extra letter. Correct them to the closest real English word. A word that looks like a name stays a name.
3. Do not add any new meaning, facts or words that were not signed. Keep who does what: "SORRY LATE ME" means "I am sorry I am late".
4. A single word stays a single word: only fix its spelling and translate it.
5. "ml" is the same meaning in natural, everyday Malayalam, written in Malayalam script.
6. Reply only with JSON: {"en": "...", "ml": "..."}.

Examples:
WATER WHERE -> {"en": "Where is the water?", "ml": "വെള്ളം എവിടെയാണ്?"}
HELO MY NAM ABEL -> {"en": "Hello, my name is Abel.", "ml": "ഹലോ, എന്റെ പേര് ആബേൽ."}
ME DOCTOR NEED -> {"en": "I need a doctor.", "ml": "എനിക്ക് ഒരു ഡോക്ടറെ വേണം."}
WATR -> {"en": "Water", "ml": "വെള്ളം"}""",

    MALAYALAM: """You turn the output of an Indian Sign Language (ISL) Malayalam fingerspelling recogniser into a sentence in Malayalam AND English.

You get Malayalam words, spelled letter by letter, in the order they were signed. Rules:
1. A word may have a wrong, missing or extra letter, vowel sign or chandrakkala (for example "അമമ" for "അമ്മ"). Correct it to the closest real Malayalam word. A word that looks like a name stays a name.
2. ISL word order can differ: reorder the words and add only small grammar endings to make one natural Malayalam sentence.
3. Do not add any new meaning, facts or words that were not signed.
4. A single word stays a single word: only fix its spelling and translate it.
5. "en" is the same meaning in natural English.
6. Reply only with JSON: {"ml": "...", "en": "..."}.

Examples:
വെളളം എവിടെ -> {"ml": "വെള്ളം എവിടെയാണ്?", "en": "Where is the water?"}
എനറെ പേര കെവിൻ -> {"ml": "എന്റെ പേര് കെവിൻ.", "en": "My name is Kevin."}
അമമ -> {"ml": "അമ്മ", "en": "Mother"}
നനദി -> {"ml": "നന്ദി", "en": "Thank you"}""",
}

# Ollama only lets the model write JSON with exactly these two text fields.
REPLY_FORMAT = {"type": "object",
                "properties": {"en": {"type": "string"}, "ml": {"type": "string"}},
                "required": ["en", "ml"]}

MALAYALAM_CHARS = re.compile("[\u0D00-\u0D7F]")   # the Malayalam block of Unicode


def build_prompt(words, language=ENGLISH):
    """
    The user message for one request.

    Args:
        words: recognised words in signing order, e.g. ["Water", "Where"].
        language: ENGLISH or MALAYALAM (the language of the words).
    Returns:
        str, e.g. "WATER WHERE ->" (English is upper case, like the examples).
    """
    if language == ENGLISH:
        words = [w.upper() for w in words]
    return " ".join(words) + " ->"


def _clean_text(text, words):
    """
    One field of the answer, made safe to show, or None.

    Keeps the first line, removes quotes and "Sentence:"-style prefixes, and
    rejects an answer much longer than the input (the model has probably
    added things that were not signed).
    """
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    if not lines:
        return None
    quotes = "\"'`“”‘’ "
    sentence = lines[0].strip(quotes)
    sentence = re.sub(r"^(sentence|english|malayalam|answer|output)\s*:\s*", "", sentence, flags=re.I)
    sentence = sentence.split("->")[-1].strip()            # model echoed "WORDS -> sentence"
    sentence = sentence.strip(quotes).strip()
    if not sentence:
        return None
    # A few grammar words may be added, but not a whole story.
    if len(sentence.split()) > 2 * len(words) + config.LLM_EXTRA_WORDS:
        return None
    return sentence


def parse_reply(text, words):
    """
    Read the model's JSON answer and make both sentences safe to show.

    Args:
        text: raw answer from the model, e.g. '{"en": "...", "ml": "..."}'.
        words: the words that were sent (to judge the length).
    Returns:
        {"en": str or None, "ml": str or None}: a field is None when it is
        empty, too long, or (for "ml") not written in Malayalam script.
        None when the answer is not JSON or both fields are unusable.
    """
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    text = re.sub(r"^```(json)?|```$", "", text).strip()   # a ```json fence, just in case
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    english = _clean_text(data.get("en"), words)
    malayalam = _clean_text(data.get("ml"), words)
    if malayalam is not None and not MALAYALAM_CHARS.search(malayalam):
        malayalam = None                                    # not Malayalam script
    if english is None and malayalam is None:
        return None
    return {"en": english, "ml": malayalam}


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

    def generate(self, words, language=ENGLISH):
        """
        Ask the model for the two sentences.

        Args:
            words: recognised words in signing order.
            language: ENGLISH or MALAYALAM (the language of the words).
        Returns:
            the model's raw answer (str, JSON text).
        Raises:
            OSError / ValueError when Ollama cannot be reached or answers badly.
        """
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": PROMPTS[language]},
                         {"role": "user", "content": build_prompt(words, language)}],
            "stream": False,
            "think": False,                       # no "thinking" step: faster answers
            "format": REPLY_FORMAT,               # the answer must be {"en": ..., "ml": ...}
            "keep_alive": config.LLM_KEEP_ALIVE,  # keep the model loaded between sentences
            "options": {"temperature": config.LLM_TEMPERATURE,
                        "num_predict": config.LLM_MAX_TOKENS},
        }
        return self._post("/api/chat", body, self.timeout)["message"]["content"]


class SentenceRefiner:
    """
    Runs the LLM in a background thread, so the camera loop never waits.

    How it is used (by the website Engine and by app.py):
      * request(words, language) whenever the words may have changed. Cheap:
        it only notes the newest words. If the LLM is busy, only the NEWEST
        words are sent next; older ones are skipped.
      * result(words, language) gives {"en": ..., "ml": ...} for exactly
        these words, or None while it is not ready (then the caller shows
        the raw words). A field can also be None (that language failed).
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
        self._cache = {}                   # key -> {"en", "ml"}, or None if rejected
        self._pending = None               # newest key waiting to be sent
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
    def _key(words, language):
        """(language, words) -> a hashable key for the cache."""
        return (language,) + tuple(w.strip() for w in words if w and w.strip())

    def request(self, words, language=ENGLISH):
        """
        Ask for the sentences of these words (does not wait).

        Args:
            words: recognised words in signing order.
            language: ENGLISH or MALAYALAM (the language of the words).
        """
        key = self._key(words, language)
        if not (self.ready and len(key) > 1) or key in self._cache:
            return
        with self._wake:
            self._pending = key
            self._wake.notify()

    def result(self, words, language=ENGLISH):
        """
        The finished sentences for these words.

        Args:
            words, language: the same as passed to request().
        Returns:
            {"en": str or None, "ml": str or None}, or None when it is not
            ready, was rejected, or the LLM is off.
        """
        return self._cache.get(self._key(words, language))

    def refine_now(self, words, language=ENGLISH):
        """
        Get the sentences and WAIT for them (used when a recording is saved).

        Args:
            words, language: as for request().
        Returns:
            {"en": ..., "ml": ...}, or None if the LLM is off or failed.
        """
        key = self._key(words, language)
        if not (self.ready and len(key) > 1):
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
        language, words = key[0], list(key[1:])
        try:
            self._cache[key] = parse_reply(self.client.generate(words, language), words)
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
