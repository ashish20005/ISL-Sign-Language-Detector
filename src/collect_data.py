"""
Phase 2: guided webcam recording of training samples.

For each sign, the script counts down, records SEQ_LEN frames, turns every
frame into a 126-number landmark vector and saves the whole sample as
    data/<sign>/<n>.npy      shape (SEQ_LEN, NUM_FEATURES) = (30, 126)

It never overwrites: numbering continues from the highest existing file,
so you can stop and resume, or record more samples later.

Examples (run from the isl-translator folder):
    .venv\\Scripts\\python src\\collect_data.py --signs hello thank_you
    .venv\\Scripts\\python src\\collect_data.py --signs nothing --sequences 40
    .venv\\Scripts\\python src\\collect_data.py            (all signs in config.SIGNS)

Keys while recording:  q = quit,  p = pause / resume
"""

import argparse
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.landmarks import LandmarkExtractor, hand_coverage  # noqa: E402
from src.render import draw_lines  # noqa: E402
from src.translator import Translator  # noqa: E402

# Colours (B, G, R)
WHITE, YELLOW, GREEN, RED, BLACK = ((255, 255, 255), (0, 255, 255),
                                    (0, 220, 0), (0, 0, 255), (0, 0, 0))


def next_sample_index(sign_dir):
    """
    Find the number to use for the next recording in a sign's folder.

    Only plain numbered files (0.npy, 1.npy, ...) count; imported files like
    include_3.npy are ignored, so the two sources never clash.

    Args:
        sign_dir: Path to data/<sign>/ (it may not exist yet).
    Returns:
        int — one more than the highest existing number, or 0 if none.
    """
    sign_dir = Path(sign_dir)
    if not sign_dir.exists():
        return 0
    numbers = [int(p.stem) for p in sign_dir.glob("*.npy")
               if re.fullmatch(r"\d+", p.stem)]
    return max(numbers) + 1 if numbers else 0


def parse_args(argv=None):
    """
    Read the command-line options.

    Args:
        argv: list of strings (None = use sys.argv).
    Returns:
        argparse.Namespace with signs, sequences, seq_len, camera, data_dir.
    """
    p = argparse.ArgumentParser(description="Record ISL training samples from the webcam.")
    p.add_argument("--signs", nargs="+", default=config.SIGNS,
                   help="sign labels to record (default: all in config.SIGNS)")
    p.add_argument("--sequences", type=int, default=config.DEFAULT_NUM_SEQUENCES,
                   help="number of samples to record per sign")
    p.add_argument("--seq-len", type=int, default=config.SEQ_LEN,
                   help="frames per sample (keep equal to config.SEQ_LEN)")
    p.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    p.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    return p.parse_args(argv)


def _overlay(frame, lines, bar_color=BLACK):
    """Draw a dark bar at the top of the frame and text lines on it."""
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30 + 38 * len(lines)), bar_color, -1)
    items = [(text, (12, 10 + 38 * i), 26, color, ml)
             for i, (text, color, ml) in enumerate(lines)]
    return draw_lines(frame, items)


class Recorder:
    """Runs the webcam loop: countdowns, recording, saving."""

    def __init__(self, args):
        """
        Args:
            args: Namespace from parse_args().
        Raises:
            SystemExit if the webcam cannot be opened.
        """
        self.args = args
        self.translator = Translator()
        self.translator.check_labels(args.signs)
        self.cap = cv2.VideoCapture(args.camera)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        if not self.cap.isOpened():
            sys.exit("Could not open the webcam. Is another app using it?")
        self.extractor = LandmarkExtractor()
        self.quit = False

    def _read(self):
        """Grab one mirrored frame and its landmarks. Returns (frame, features)."""
        ok, frame = self.cap.read()
        if not ok:
            sys.exit("Lost the webcam feed.")
        frame = cv2.flip(frame, 1)
        features, results = self.extractor.process(frame)
        self.extractor.draw(frame, results)
        return frame, features

    def _handle_keys(self):
        """Check the keyboard: q quits, p pauses until p is pressed again."""
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            self.quit = True
        elif key == ord("p"):
            while True:
                frame, _ = self._read()
                frame = _overlay(frame, [("PAUSED — press p to continue", YELLOW, False)])
                cv2.imshow("Collect data", frame)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("p"):
                    break
                if k == ord("q"):
                    self.quit = True
                    break

    def countdown(self, sign, sample_no, total, seconds):
        """
        Show a live preview with 'Get ready' text for a few seconds.

        Args:
            sign: label being recorded; sample_no / total: progress numbers;
            seconds: length of the countdown.
        """
        en, ml = self.translator.translate(sign)
        shown = en or "nothing (rest hands / move randomly)"
        end = time.time() + seconds
        while time.time() < end and not self.quit:
            frame, _ = self._read()
            left = int(end - time.time()) + 1
            frame = _overlay(frame, [
                (f"Get ready: {shown.upper()} — sample {sample_no}/{total}", WHITE, False),
                (ml, YELLOW, True) if ml else ("", WHITE, False),
                (f"Starting in {left}...   (p pause, q quit)", GREEN, False),
            ])
            cv2.imshow("Collect data", frame)
            self._handle_keys()

    def record_one(self, sign, sample_no, total):
        """
        Record SEQ_LEN frames of landmarks.

        Returns:
            (seq_len, NUM_FEATURES) float32 array, or None if the user quit.
        """
        sequence = []
        while len(sequence) < self.args.seq_len and not self.quit:
            frame, features = self._read()
            sequence.append(features)
            frame = _overlay(frame, [
                (f"RECORDING {sign.upper()}  {sample_no}/{total}", WHITE, False),
                (f"frame {len(sequence)}/{self.args.seq_len}", WHITE, False),
            ], bar_color=RED)
            cv2.imshow("Collect data", frame)
            self._handle_keys()
        return None if self.quit else np.array(sequence, dtype=np.float32)

    def run(self):
        """Record every requested sign, then print a summary."""
        saved = {}
        try:
            for sign in self.args.signs:
                sign_dir = self.args.data_dir / sign
                sign_dir.mkdir(parents=True, exist_ok=True)
                saved[sign] = 0
                done = 0
                while done < self.args.sequences and not self.quit:
                    wait = config.COUNTDOWN_FIRST if done == 0 else config.COUNTDOWN_BETWEEN
                    self.countdown(sign, done + 1, self.args.sequences, wait)
                    seq = self.record_one(sign, done + 1, self.args.sequences)
                    if seq is None:
                        break
                    # A real sign must actually show hands; 'nothing' may not.
                    if sign != config.IDLE_LABEL and hand_coverage(seq) < config.MIN_HAND_COVERAGE:
                        print(f"  {sign}: hands not visible enough — sample discarded, retrying")
                        continue
                    index = next_sample_index(sign_dir)
                    np.save(sign_dir / f"{index}.npy", seq)
                    done += 1
                    saved[sign] += 1
                if self.quit:
                    break
        finally:
            self.cap.release()
            self.extractor.close()
            cv2.destroyAllWindows()

        print("\nSaved this session:")
        for sign, n in saved.items():
            total = len(list((self.args.data_dir / sign).glob("*.npy")))
            print(f"  {sign:12s} +{n:3d}   (now {total} files)")


def main(argv=None):
    """Entry point: parse arguments and start recording."""
    Recorder(parse_args(argv)).run()


if __name__ == "__main__":
    main()
