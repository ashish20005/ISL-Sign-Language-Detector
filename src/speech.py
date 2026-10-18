"""
Optional: offline text-to-speech for the translated sentence.

Uses the speech engine built into Windows (System.Speech, the same voices as
Narrator), called through PowerShell, so it needs no extra Python packages
and works without internet. The text is sent through stdin as UTF-8, so
quotes and Malayalam letters can't break the command.

Language support: Windows normally only has English voices installed. If a
Malayalam (ml-IN) voice is ever installed, Malayalam is spoken too;
otherwise only English is spoken.

On non-Windows systems the speaker is simply disabled.
"""

import subprocess
import sys

# PowerShell script: read text from stdin, pick a voice for the culture, speak.
_PS_SCRIPT = (
    "[Console]::InputEncoding=[Text.Encoding]::UTF8;"
    "Add-Type -AssemblyName System.Speech;"
    "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
    "$v=$s.GetInstalledVoices()|?{{$_.VoiceInfo.Culture.Name -eq '{culture}'}}|select -First 1;"
    "if($v){{$s.SelectVoice($v.VoiceInfo.Name)}};"
    "$s.Speak([Console]::In.ReadToEnd())"
)

_PS_LIST_CULTURES = (
    "Add-Type -AssemblyName System.Speech;"
    "(New-Object System.Speech.Synthesis.SpeechSynthesizer).GetInstalledVoices()"
    "|%{$_.VoiceInfo.Culture.Name}"
)


def build_command(culture="en-US"):
    """
    The command line that speaks stdin text with a voice of the given language.

    Args:
        culture: language code, e.g. "en-US" or "ml-IN".
    Returns:
        list of str for subprocess.
    """
    return ["powershell", "-NoProfile", "-NonInteractive", "-Command",
            _PS_SCRIPT.format(culture=culture)]


def installed_cultures():
    """
    Languages of the installed Windows voices.

    Returns:
        set of culture codes like {"en-US", "en-GB"}; empty if unavailable.
    """
    if sys.platform != "win32":
        return set()
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                              _PS_LIST_CULTURES], capture_output=True, text=True, timeout=20)
        return {line.strip() for line in out.stdout.splitlines() if line.strip()}
    except (OSError, subprocess.SubprocessError):
        return set()


class Speaker:
    """Speaks sentences in the background so the video never freezes."""

    def __init__(self):
        """Checks which voices exist. Speaking is disabled if there are none."""
        cultures = installed_cultures()
        self.enabled = any(c.startswith("en") for c in cultures)
        self.malayalam = "ml-IN" in cultures
        self._process = None

    def is_busy(self):
        """True while a sentence is still being spoken."""
        return self._process is not None and self._process.poll() is None

    def say(self, english, malayalam=""):
        """
        Speak the sentence without blocking. Ignored if still speaking or
        if speech is unavailable.

        Args:
            english: English sentence (str).
            malayalam: Malayalam sentence (str); spoken only if a Malayalam
                voice is installed.
        Returns:
            True if speaking started, False otherwise.
        """
        if not self.enabled or not english.strip() or self.is_busy():
            return False
        # one PowerShell run per language, chained so they play one after another
        jobs = [("en-US", english)]
        if self.malayalam and malayalam.strip():
            jobs.append(("ml-IN", malayalam))
        self._process = _start_chain(jobs)
        return True

    def stop(self):
        """Stop speaking immediately (used when the app quits)."""
        if self.is_busy():
            self._process.terminate()


def _start_chain(jobs):
    """
    Start speaking the first job; a tiny Python helper runs the rest in order.

    Args:
        jobs: list of (culture, text).
    Returns:
        subprocess.Popen of the running chain.
    """
    code = (
        "import subprocess,sys,json;"
        "from src.speech import build_command;"
        "jobs=json.loads(sys.stdin.read());"
        "[subprocess.run(build_command(c),input=t.encode('utf-8')) for c,t in jobs]"
    )
    import json
    from pathlib import Path
    root = str(Path(__file__).resolve().parent.parent)
    proc = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, cwd=root,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    proc.stdin.write(json.dumps(jobs).encode("utf-8"))
    proc.stdin.close()
    return proc


if __name__ == "__main__":
    # Quick test: python src/speech.py
    sp = Speaker()
    print("speech enabled:", sp.enabled, "| Malayalam voice:", sp.malayalam)
    if sp.say("Hello. Thank you. Water.", "നമസ്കാരം നന്ദി വെള്ളം"):
        sp._process.wait()
