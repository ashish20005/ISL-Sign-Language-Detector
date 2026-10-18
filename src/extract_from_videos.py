"""
Phase 6: turn sign-language videos (e.g. the INCLUDE dataset) into training
samples in the same format as our own recordings.

Works for ANY folder of videos where the folder name is the sign:
    raw/include/Greetings/1. Hello/MVI_0001.MOV
    raw/include/Greetings/1. Hello/MVI_0002.MOV
                          ^^^^^^^^ word folder -> label "hello"

For each video:
  1. run every frame through the SAME landmarks.py (mirrored, like the webcam)
  2. cut off the idle frames at the start/end where no hand is visible
  3. skip the video if hands are missing in most frames
  4. resample to exactly SEQ_LEN (30) frames
  5. save as data/<label>/include_<n>.npy   shape (30, 126)

Examples:
    .venv\\Scripts\\python src\\extract_from_videos.py --list
    .venv\\Scripts\\python src\\extract_from_videos.py --words hello water food doctor
    .venv\\Scripts\\python src\\extract_from_videos.py --words "thank you" --map "thank you=thank_you"
"""

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.landmarks import hand_coverage  # noqa: E402


# ======================================================================
# Pure helpers (unit-tested in tests/test_extract_from_videos.py)
# ======================================================================

def normalise_name(name):
    """
    Turn a dataset folder name or a typed word into a clean label.

    "12. Thank you" -> "thank_you",  "Good Morning" -> "good_morning",
    "water" -> "water".

    Args:
        name: folder name or word (str).
    Returns:
        lowercase label with underscores (str).
    """
    name = re.sub(r"^\s*\d+\s*[.)\-_]?\s*", "", name)      # drop leading "12. "
    name = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_")
    return name.lower()


def parse_mapping(pairs):
    """
    Read --map options like "thank you=thank_you".

    Args:
        pairs: list of "dataset word=our label" strings (or None).
    Returns:
        dict {normalised dataset word: our label}.
    Raises:
        ValueError if a pair has no "=".
    """
    mapping = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"--map needs the form 'dataset word=our_label', got '{pair}'")
        src, dst = pair.split("=", 1)
        mapping[normalise_name(src)] = dst.strip()
    return mapping


def find_word_folders(root):
    """
    Find every folder that directly contains video files.

    Args:
        root: top folder to search (e.g. raw/include).
    Returns:
        dict {normalised word: [list of video Paths]}, merged across
        categories if the same word appears more than once.
    """
    words = defaultdict(list)
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and path.suffix.lower() in config.VIDEO_EXTENSIONS:
            words[normalise_name(path.parent.name)].append(path)
    return dict(words)


def trim_idle(sequence):
    """
    Remove frames at the start and end where no hand is visible
    (signers usually start and finish with hands down).

    Args:
        sequence: (T, NUM_FEATURES) array.
    Returns:
        (T', NUM_FEATURES) array; unchanged if no frame has hands.
    """
    hands = np.any(sequence[:, :2 * config.HAND_FEATURES] != 0, axis=1)
    if not hands.any():
        return sequence
    first, last = np.argmax(hands), len(hands) - 1 - np.argmax(hands[::-1])
    return sequence[first:last + 1]


def _blocks(num_features):
    """Column ranges for each body part: left hand, right hand, (pose)."""
    h = config.HAND_FEATURES
    blocks = [(0, h), (h, 2 * h)]
    if num_features > 2 * h:
        blocks.append((2 * h, num_features))
    return blocks


def resample_sequence(sequence, seq_len=config.SEQ_LEN):
    """
    Stretch or squeeze a sequence of any length to exactly seq_len frames.

    We pick seq_len evenly spaced time points. For a point that falls between
    two real frames we blend them (linear interpolation) — but only if the
    hand exists in BOTH frames. Blending a real hand with a missing one (all
    zeros) would create a fake, shrunken hand, so then we take the nearest
    frame instead.

    Args:
        sequence: (T, NUM_FEATURES) array, T >= 1.
        seq_len: wanted number of frames.
    Returns:
        (seq_len, NUM_FEATURES) float32 array.
    """
    sequence = np.asarray(sequence, dtype=np.float32)
    T, F = sequence.shape
    if T == 1:
        return np.repeat(sequence, seq_len, axis=0)

    positions = np.linspace(0, T - 1, seq_len)
    lo = np.floor(positions).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    frac = (positions - lo)[:, None]
    out = np.empty((seq_len, F), dtype=np.float32)

    for start, end in _blocks(F):
        a, b = sequence[lo, start:end], sequence[hi, start:end]
        both = np.any(a != 0, axis=1) & np.any(b != 0, axis=1)
        nearest = np.where(frac < 0.5, a, b)
        blended = a * (1 - frac) + b * frac
        out[:, start:end] = np.where(both[:, None], blended, nearest)
    return out


def next_include_index(sign_dir):
    """
    Next free number for include_<n>.npy in a sign's folder.

    Args:
        sign_dir: Path to data/<label>/.
    Returns:
        int.
    """
    pattern = re.compile(re.escape(config.INCLUDE_PREFIX) + r"(\d+)")
    numbers = [int(m.group(1)) for p in Path(sign_dir).glob("*.npy")
               if (m := pattern.fullmatch(p.stem))]
    return max(numbers) + 1 if numbers else 0


# ======================================================================
# Video processing
# ======================================================================

def video_to_sequence(path, extractor):
    """
    Run every frame of a video through the landmark extractor.

    Args:
        path: video file Path.
        extractor: an open LandmarkExtractor (video mode).
    Returns:
        (T, NUM_FEATURES) float32 array (T = number of frames), or None if
        the video can't be read.
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if w > config.VIDEO_MAX_WIDTH:                # smaller = much faster
            scale = config.VIDEO_MAX_WIDTH / w
            frame = cv2.resize(frame, (config.VIDEO_MAX_WIDTH, int(h * scale)))
        frame = cv2.flip(frame, 1)                    # same mirroring as the webcam
        features, _ = extractor.process(frame)
        frames.append(features)
    cap.release()
    return np.array(frames, dtype=np.float32) if frames else None


def parse_args(argv=None):
    """Command-line options."""
    p = argparse.ArgumentParser(description="Extract landmark sequences from sign videos.")
    p.add_argument("--src", type=Path, default=config.RAW_DIR / "include",
                   help="folder of videos (word folder name = sign)")
    p.add_argument("--words", nargs="+",
                   help="which words to import (default: all found)")
    p.add_argument("--map", nargs="+", metavar="WORD=LABEL",
                   help='rename words, e.g. "thank you=thank_you"')
    p.add_argument("--dest", type=Path, default=config.DATA_DIR)
    p.add_argument("--min-coverage", type=float, default=config.MIN_HAND_COVERAGE,
                   help="skip videos with hands in fewer than this share of frames")
    p.add_argument("--limit", type=int, default=None,
                   help="max videos per word (for a quick test)")
    p.add_argument("--list", action="store_true", help="only list the words found")
    return p.parse_args(argv)


def main(argv=None):
    """Find videos, extract landmarks, save samples, print a summary."""
    args = parse_args(argv)
    if not args.src.exists():
        sys.exit(f"{args.src} does not exist. See raw/README.md for the expected layout.")
    found = find_word_folders(args.src)
    if not found:
        sys.exit(f"No videos ({', '.join(sorted(config.VIDEO_EXTENSIONS))}) found under {args.src}")

    if args.list:
        print(f"{len(found)} words in {args.src}:")
        for word, videos in sorted(found.items()):
            print(f"  {word:25s} {len(videos)} videos")
        return

    mapping = parse_mapping(args.map)
    wanted = [normalise_name(w) for w in args.words] if args.words else sorted(found)
    missing = [w for w in wanted if w not in found]
    if missing:
        print(f"Warning: not found in {args.src}: {missing}  (use --list to see names)")

    from src.landmarks import LandmarkExtractor
    from src.translator import Translator
    known = Translator().mapping

    summary = []
    for word in wanted:
        if word not in found:
            continue
        label = mapping.get(word, word)
        if label not in known:
            print(f"Warning: '{label}' is not in signs.json yet — add its English and "
                  f"Malayalam before training.")
        sign_dir = args.dest / label
        sign_dir.mkdir(parents=True, exist_ok=True)
        videos = found[word][:args.limit] if args.limit else found[word]
        saved = skipped = 0
        for i, video in enumerate(videos, 1):
            print(f"  [{label}] {i}/{len(videos)} {video.name} ...", end=" ", flush=True)
            # a fresh extractor per video so hand tracking doesn't carry over
            with LandmarkExtractor() as extractor:
                seq = video_to_sequence(video, extractor)
            if seq is None:
                print("unreadable, skipped")
                skipped += 1
                continue
            coverage = hand_coverage(seq)
            if coverage < args.min_coverage:
                print(f"hands in only {coverage:.0%} of frames, skipped")
                skipped += 1
                continue
            sample = resample_sequence(trim_idle(seq))
            np.save(sign_dir / f"{config.INCLUDE_PREFIX}{next_include_index(sign_dir)}.npy", sample)
            saved += 1
            print(f"ok ({len(seq)} frames, hands {coverage:.0%})")
        summary.append((word, label, len(videos), saved, skipped))

    print("\nSummary:")
    print(f"  {'dataset word':22s} {'label':14s} videos  saved  skipped")
    for word, label, n, saved, skipped in summary:
        print(f"  {word:22s} {label:14s} {n:6d} {saved:6d} {skipped:8d}")


if __name__ == "__main__":
    main()
