"""
Session recordings: save, list and delete recorded translator sessions.

A "session" runs from Start Camera to Stop Camera on the Translator page.
The browser records the video it shows (with the hand skeletons); the server
(web_server.py) collects every translation made meanwhile, with the second it
happened, and this file stores both in config.RECORDINGS_DIR:

    recordings/<id>.webm   the video (or .mp4, depending on the browser)
    recordings/<id>.jpg    a small picture for the history list (may be missing)
    recordings/<id>.json   name, time, length, mode and the translations:
        {"id": "20261215-163012", "name": "Doctor visit", "started": "2026-12-15T16:30:12",
         "duration": 42.5, "mode": "spell", "video": "20261215-163012.webm",
         "thumb": "20261215-163012.jpg",
         "items": [{"t": 3.2, "label": "HELLO", "en": "HELLO", "ml": "നമസ്കാരം",
                    "confidence": 0.99, "demo": false}, ...],
         "english": "Hello ...", "malayalam": "നമസ്കാരം ...",   # the LLM's sentences
         "signed": "HELLO ...", "signed_ml": "നമസ്കാരം ..."}     # the raw words

The id is the start time, so names sort by date. Only names that match the
id pattern are ever read, served or deleted, so a request can never reach a
file outside the folder.

Everything here is plain file handling, unit-tested in tests/test_recordings.py.
"""

import json
import os
import re
import shutil
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

ID_PATTERN = re.compile(r"^\d{8}-\d{6}(-\d{1,3})?$")          # 20261215-163012 or ...-2
FILE_PATTERN = re.compile(r"^(\d{8}-\d{6}(?:-\d{1,3})?)\.(webm|mp4|jpg)$")
VIDEO_TYPES = {"video/webm": "webm", "video/mp4": "mp4"}       # upload Content-Type -> extension
MAX_NAME_LENGTH = 60


def clean_name(name):
    """
    Check and tidy the name the user typed for a translation session.

    Control characters are removed and runs of spaces become one space.
    Any language is fine (e.g. Malayalam names).

    Args:
        name: the typed name.
    Returns:
        the cleaned name (1 to MAX_NAME_LENGTH characters).
    Raises:
        ValueError if it is not text, is empty, or is too long.
    """
    if not isinstance(name, str):
        raise ValueError("Please enter a name for this translation.")
    name = "".join(" " if unicodedata.category(c) in ("Cc", "Zl", "Zp") else c for c in name)
    name = " ".join(name.split())
    if not name:
        raise ValueError("Please enter a name for this translation.")
    if len(name) > MAX_NAME_LENGTH:
        raise ValueError(f"The name is too long (at most {MAX_NAME_LENGTH} characters).")
    return name


def valid_id(session_id):
    """True if `session_id` looks like an id made by new_id() (nothing else is allowed)."""
    return isinstance(session_id, str) and bool(ID_PATTERN.match(session_id))


def new_id(folder, now=None):
    """
    A new, unused session id from the start time, e.g. "20261215-163012".

    Args:
        folder: the recordings folder (to avoid taking an existing id).
        now: datetime to use (default: now).
    Returns:
        str id; "-2", "-3", ... is added if that second is already taken.
    """
    base = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    folder = Path(folder)
    candidate, n = base, 1
    while (folder / f"{candidate}.json").exists() or (folder / f"{candidate}.part").exists():
        n += 1
        candidate = f"{base}-{n}"
    return candidate


def video_extension(content_type):
    """
    File extension for an uploaded video.

    Args:
        content_type: the upload's Content-Type, e.g. "video/webm;codecs=vp9".
    Returns:
        "webm" or "mp4".
    Raises:
        ValueError for any other type.
    """
    base = (content_type or "").split(";")[0].strip().lower()
    if base not in VIDEO_TYPES:
        raise ValueError(f"Unsupported video type: {content_type!r} (use video/webm or video/mp4)")
    return VIDEO_TYPES[base]


def joined_text(items, key):
    """All non-empty `key` texts ("en" or "ml") of the items, space-separated."""
    return " ".join(item[key] for item in items if item.get(key))


def save_session(folder, session, video_path, extension):
    """
    Store a finished session: move the uploaded video into place and write
    the thumbnail and the JSON file. The JSON is written LAST, so a session
    only appears in the list once it is complete.

    Args:
        folder: the recordings folder.
        session: dict with id, name, started, duration, mode, items, thumb_jpeg
            (bytes or None) and optionally sentence (the LLM's {"en": ..., "ml": ...}).
        video_path: the uploaded video (a temporary file in `folder`); it is moved.
        extension: "webm" or "mp4".
    Returns:
        the saved metadata dict (the JSON content).
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sid = session["id"]
    video_name = f"{sid}.{extension}"
    os.replace(video_path, folder / video_name)       # same folder: an instant rename

    thumb_name = None
    if session.get("thumb_jpeg"):
        thumb_name = f"{sid}.jpg"
        (folder / thumb_name).write_bytes(session["thumb_jpeg"])

    items = session["items"]
    sentence = session.get("sentence") or {}            # the LLM's {"en", "ml"}, if any
    meta = {
        "id": sid,
        "name": session.get("name") or "",
        "started": session["started"],
        "duration": round(float(session["duration"]), 1),
        "mode": session["mode"],
        "video": video_name,
        "thumb": thumb_name,
        "items": items,
        # The LLM's sentences (src/llm.py) when there are some, else the raw words
        "english": sentence.get("en") or joined_text(items, "en"),
        "malayalam": sentence.get("ml") or joined_text(items, "ml"),
        "signed": joined_text(items, "en"),               # the raw words, before the LLM
        "signed_ml": joined_text(items, "ml"),
    }
    tmp = folder / f"{sid}.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, folder / f"{sid}.json")
    return meta


def list_sessions(folder):
    """
    Every complete saved session, newest first.

    Args:
        folder: the recordings folder (may not exist yet).
    Returns:
        list of metadata dicts. Files that are broken or whose video is
        missing are skipped, so one bad file never breaks the page.
    """
    folder = Path(folder)
    if not folder.is_dir():
        return []
    sessions = []
    for path in folder.glob("*.json"):
        if not valid_id(path.stem):
            continue
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if meta.get("id") != path.stem or not (folder / str(meta.get("video"))).is_file():
            continue
        sessions.append(meta)
    sessions.sort(key=lambda m: m["id"], reverse=True)
    return sessions


def delete_session(folder, session_id):
    """
    Delete one saved session (video, picture and JSON).

    Args:
        folder: the recordings folder.
        session_id: id from list_sessions().
    Returns:
        True if anything was deleted.
    Raises:
        ValueError for an id that doesn't match the id pattern.
    """
    if not valid_id(session_id):
        raise ValueError(f"Bad recording id: {session_id!r}")
    folder = Path(folder)
    deleted = False
    # JSON first: then the session disappears from the list even if a video
    # file is still open in the browser and can't be removed right now.
    for name in (f"{session_id}.json", f"{session_id}.webm", f"{session_id}.mp4",
                 f"{session_id}.jpg"):
        path = folder / name
        try:
            path.unlink()
            deleted = True
        except FileNotFoundError:
            pass
        except PermissionError:
            pass                                # Windows: file in use; the JSON is gone anyway
    return deleted


def recording_file(folder, name):
    """
    The file for a URL like /recordings/<name>, if it is allowed.

    Args:
        folder: the recordings folder.
        name: file name from the URL, e.g. "20261215-163012.webm".
    Returns:
        Path, or None if the name is not a recording file or doesn't exist.
    """
    if not FILE_PATTERN.match(name or ""):
        return None
    path = Path(folder) / name
    return path if path.is_file() else None


def parse_range(header, size):
    """
    Read an HTTP Range header ("bytes=0-1023"), so the video player can seek.

    Args:
        header: the Range header value, or None.
        size: file size in bytes.
    Returns:
        (start, end) inclusive byte positions for a 206 answer,
        None to send the whole file (no header or a form we don't support),
        or "invalid" for a range outside the file (416 answer).
    """
    if not header:
        return None
    match = re.fullmatch(r"\s*bytes=(\d*)-(\d*)\s*", header)
    if not match or (match[1] == "" and match[2] == ""):
        return None                              # e.g. several ranges: send everything
    if match[1] == "":                           # "bytes=-500" = the last 500 bytes
        length = int(match[2])
        if length == 0 or size == 0:
            return "invalid"
        return max(0, size - length), size - 1
    start = int(match[1])
    end = int(match[2]) if match[2] else size - 1
    if start >= size or end < start:
        return "invalid"
    return start, min(end, size - 1)


def free_space_ok(folder, needed_bytes):
    """True if the disk holding `folder` has room for `needed_bytes` plus 100 MB."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(folder).free > needed_bytes + 100 * 1024 * 1024
