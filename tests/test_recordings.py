"""Tests for src/recordings.py: ids, saving, listing, deleting, safe file names, Range."""

import json
from datetime import datetime

import pytest

from src import recordings


def make_session(sid, items=None, thumb=b"\xff\xd8jpeg"):
    return {"id": sid, "name": "Test", "started": "2026-12-15T16:30:12", "duration": 12.34, "mode": "spell",
            "items": items or [], "thumb_jpeg": thumb}


def save(folder, sid, items=None, thumb=b"\xff\xd8jpeg", ext="webm"):
    part = folder / f"{sid}.part"
    part.write_bytes(b"video-bytes")
    return recordings.save_session(folder, make_session(sid, items, thumb), part, ext)


def test_new_id_uses_time_and_avoids_taken_ids(tmp_path):
    now = datetime(2026, 12, 15, 16, 30, 12)
    assert recordings.new_id(tmp_path, now) == "20261215-163012"
    (tmp_path / "20261215-163012.json").write_text("{}")
    assert recordings.new_id(tmp_path, now) == "20261215-163012-2"
    (tmp_path / "20261215-163012-2.part").write_bytes(b"")     # an upload in progress
    assert recordings.new_id(tmp_path, now) == "20261215-163012-3"


@pytest.mark.parametrize("sid, ok", [("20261215-163012", True), ("20261215-163012-2", True),
                                     ("../x", False), ("20261215-163012.json", False),
                                     ("", False), (None, False), ("2026-12-15", False)])
def test_valid_id(sid, ok):
    assert recordings.valid_id(sid) is ok


def test_video_extension():
    assert recordings.video_extension("video/webm;codecs=vp9") == "webm"
    assert recordings.video_extension("video/mp4") == "mp4"
    with pytest.raises(ValueError):
        recordings.video_extension("text/html")


def test_save_and_list_session(tmp_path):
    items = [{"t": 1.5, "label": "HI", "en": "HI", "ml": "HI", "confidence": 0.99, "demo": False},
             {"t": 4.0, "label": "water", "en": "Water", "ml": "വെള്ളം", "confidence": 0.95,
              "demo": False}]
    meta = save(tmp_path, "20261215-163012", items)
    assert meta["english"] == "HI Water" and meta["malayalam"] == "HI വെള്ളം"
    assert meta["duration"] == 12.3 and meta["video"] == "20261215-163012.webm"
    assert (tmp_path / "20261215-163012.webm").read_bytes() == b"video-bytes"
    assert (tmp_path / "20261215-163012.jpg").exists()
    assert not (tmp_path / "20261215-163012.part").exists()
    on_disk = json.loads((tmp_path / "20261215-163012.json").read_text(encoding="utf-8"))
    assert on_disk == meta
    assert recordings.list_sessions(tmp_path) == [meta]


def test_list_is_newest_first_and_skips_broken_files(tmp_path):
    save(tmp_path, "20261215-100000")
    save(tmp_path, "20261215-120000", thumb=None)
    (tmp_path / "20261215-130000.json").write_text("not json")            # broken
    save(tmp_path, "20261215-140000")
    (tmp_path / "20261215-140000.webm").unlink()                          # video missing
    (tmp_path / "notes.json").write_text("{}")                            # not a recording
    ids = [m["id"] for m in recordings.list_sessions(tmp_path)]
    assert ids == ["20261215-120000", "20261215-100000"]
    assert recordings.list_sessions(tmp_path)[0]["thumb"] is None


def test_list_of_missing_folder_is_empty(tmp_path):
    assert recordings.list_sessions(tmp_path / "nope") == []


def test_delete_session(tmp_path):
    save(tmp_path, "20261215-163012")
    assert recordings.delete_session(tmp_path, "20261215-163012") is True
    assert list(tmp_path.iterdir()) == []
    assert recordings.delete_session(tmp_path, "20261215-163012") is False
    with pytest.raises(ValueError):
        recordings.delete_session(tmp_path, "../config")


def test_recording_file_only_allows_recording_names(tmp_path):
    save(tmp_path, "20261215-163012")
    assert recordings.recording_file(tmp_path, "20261215-163012.webm") is not None
    assert recordings.recording_file(tmp_path, "20261215-163012.json") is None
    assert recordings.recording_file(tmp_path, "../config.py") is None
    assert recordings.recording_file(tmp_path, "20261215-000000.webm") is None   # missing


@pytest.mark.parametrize("header, expected", [
    (None, None), ("bytes=0-99", (0, 99)), ("bytes=10-", (10, 999)), ("bytes=-100", (900, 999)),
    ("bytes=900-5000", (900, 999)), ("bytes=1000-", "invalid"), ("bytes=5-2", "invalid"),
    ("bytes=0-1,5-9", None), ("items=0-1", None), ("bytes=-0", "invalid")])
def test_parse_range(header, expected):
    assert recordings.parse_range(header, 1000) == expected


@pytest.mark.parametrize("raw, clean", [("Doctor visit", "Doctor visit"), ("  a \t b\n ", "a b"),
                                        ("ഡോക്ടർ", "ഡോക്ടർ"), ("x" * 60, "x" * 60)])
def test_clean_name_tidies(raw, clean):
    assert recordings.clean_name(raw) == clean


@pytest.mark.parametrize("raw", ["", "   ", "\n\t", None, 5, "x" * 61])
def test_clean_name_rejects(raw):
    with pytest.raises(ValueError):
        recordings.clean_name(raw)


def test_saved_session_keeps_its_name(tmp_path):
    meta = save(tmp_path, "20261215-163012")
    assert meta["name"] == "Test" and recordings.list_sessions(tmp_path)[0]["name"] == "Test"
