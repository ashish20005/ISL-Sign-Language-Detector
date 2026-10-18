"""
Phase 3a: load the recorded samples and prepare them for training.

Steps:
  1. load_dataset()   read every data/<sign>/*.npy into one big array
  2. split_dataset()  70% train / 15% validation / 15% test, "stratified"
                      (every sign keeps the same proportions in each part)
  3. augment_*()      make extra, slightly changed copies of TRAINING samples
                      only, so the model sees more variety (never augment the
                      test set — that would make the scores dishonest)

Shapes used throughout:
    X: (num_samples, SEQ_LEN, NUM_FEATURES) = (N, 30, 126)
    y: (num_samples,) integer class ids
"""

import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


# ======================================================================
# Loading
# ======================================================================

def source_of(path):
    """
    Tell where a sample came from, using its file name.

    Args:
        path: Path or str of an .npy file.
    Returns:
        config.SOURCE_INCLUDE for "include_<n>.npy", else config.SOURCE_OWN.
    """
    name = Path(path).name
    return config.SOURCE_INCLUDE if name.startswith(config.INCLUDE_PREFIX) else config.SOURCE_OWN


def discover_labels(data_dir=config.DATA_DIR):
    """
    List the signs that have at least one sample, alphabetically.

    Args:
        data_dir: folder containing one sub-folder per sign.
    Returns:
        list of label strings. The position in this list is the class id.
    """
    data_dir = Path(data_dir)
    return sorted(d.name for d in data_dir.iterdir()
                  if d.is_dir() and any(d.glob("*.npy")))


def load_dataset(data_dir=config.DATA_DIR, labels=None):
    """
    Read all samples from disk.

    Args:
        data_dir: folder with data/<sign>/<n>.npy files.
        labels: list of labels to load (None = every folder with data).
    Returns:
        (X, y, labels, paths):
          X      — (N, SEQ_LEN, NUM_FEATURES) float32
          y      — (N,) int class ids (index into labels)
          labels — list of label strings
          paths  — list of N file paths (str), used for source and split records
    Raises:
        ValueError if there is no data, or a file has the wrong shape.
    """
    data_dir = Path(data_dir)
    if labels is None:
        labels = discover_labels(data_dir)
    if not labels:
        raise ValueError(f"No .npy samples found in {data_dir}. Record some first.")

    expected = (config.SEQ_LEN, config.NUM_FEATURES)
    X, y, paths = [], [], []
    for class_id, label in enumerate(labels):
        for path in sorted((data_dir / label).glob("*.npy")):
            seq = np.load(path)
            if seq.shape != expected:
                raise ValueError(f"{path} has shape {seq.shape}, expected {expected}. "
                                 "Was it recorded with a different SEQ_LEN or feature setting?")
            X.append(seq)
            y.append(class_id)
            paths.append(str(path))
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64), list(labels), paths


def load_files(paths, labels):
    """
    Load a specific list of sample files (e.g. the saved test split).

    Args:
        paths: list of .npy file paths; the parent folder name is the label.
        labels: list of label strings, as saved by train.py.
    Returns:
        (X, y): (N, SEQ_LEN, NUM_FEATURES) float32 and (N,) int arrays.
    """
    index = {label: i for i, label in enumerate(labels)}
    X = np.array([np.load(p) for p in paths], dtype=np.float32)
    y = np.array([index[Path(p).parent.name] for p in paths], dtype=np.int64)
    return X, y


# ======================================================================
# Splitting
# ======================================================================

def split_dataset(X, y, paths, test_fraction=config.TEST_FRACTION,
                  val_fraction=config.VAL_FRACTION, seed=config.RANDOM_SEED):
    """
    Split into train / validation / test, keeping every sign's share equal.

    Args:
        X, y, paths: output of load_dataset().
        test_fraction, val_fraction: share of ALL samples for test and val.
        seed: random seed so the split is the same every time.
    Returns:
        dict {"train": (X, y, paths), "val": (...), "test": (...)}
    Raises:
        ValueError if some sign has too few samples to split.
    """
    from sklearn.model_selection import train_test_split

    counts = np.bincount(y)
    if counts.min() < 7:
        raise ValueError(f"Every sign needs at least 7 samples to split 70/15/15; "
                         f"smallest class has {counts.min()}.")
    idx = np.arange(len(y))
    idx_rest, idx_test = train_test_split(idx, test_size=test_fraction,
                                          stratify=y, random_state=seed)
    # val_fraction is of the whole dataset, so rescale it to the remaining part
    idx_train, idx_val = train_test_split(idx_rest,
                                          test_size=val_fraction / (1 - test_fraction),
                                          stratify=y[idx_rest], random_state=seed)

    def pick(ids):
        """Select the samples at these positions: (X, y, paths)."""
        return X[ids], y[ids], [paths[i] for i in ids]

    return {"train": pick(idx_train), "val": pick(idx_val), "test": pick(idx_test)}


# ======================================================================
# Augmentation (training data only)
# ======================================================================

def _as_points(sequence):
    """(T, F) -> (T, F/3, 3) so each row is one (x, y, z) point."""
    return sequence.reshape(sequence.shape[0], -1, 3)


def augment_sequence(sequence, rng):
    """
    Make one randomly changed copy of a sample.

    Changes (all small, so the sign still looks the same):
      - scale:      multiply all points by 0.9 - 1.1
      - rotation:   rotate x, y by up to +/-15 degrees (a tilted hand)
      - jitter:     add a little random noise to every point
      - time shift: move the sign up to 3 frames earlier or later

    Missing hands (all zeros) stay zeros, so the model still learns
    "zeros = no hand".

    Args:
        sequence: (SEQ_LEN, NUM_FEATURES) array.
        rng: numpy.random.Generator (pass one in so results are repeatable).
    Returns:
        (SEQ_LEN, NUM_FEATURES) float32 array.
    """
    points = _as_points(np.array(sequence, dtype=np.float32))
    present = np.any(points != 0, axis=2, keepdims=True)     # True where a point exists

    # scale
    points = points * rng.uniform(0.9, 1.1)

    # rotation in the image plane (around each part's origin = wrist / shoulders)
    angle = np.deg2rad(rng.uniform(-15, 15))
    c, s = np.cos(angle), np.sin(angle)
    x, yy = points[..., 0].copy(), points[..., 1].copy()
    points[..., 0] = c * x - s * yy
    points[..., 1] = s * x + c * yy

    # jitter
    points = points + rng.normal(0, 0.02, size=points.shape)

    # keep missing parts at exactly zero
    points = points * present

    # time shift: repeat the first/last frame to fill the gap
    shift = int(rng.integers(-3, 4))
    if shift > 0:
        points = np.concatenate([np.repeat(points[:1], shift, axis=0), points[:-shift]])
    elif shift < 0:
        points = np.concatenate([points[-shift:], np.repeat(points[-1:], -shift, axis=0)])

    return points.reshape(sequence.shape).astype(np.float32)


def augment_dataset(X, y, copies=config.AUGMENT_COPIES, seed=config.RANDOM_SEED):
    """
    Return the originals plus `copies` augmented versions of each sample.

    Args:
        X: (N, SEQ_LEN, NUM_FEATURES) training samples.
        y: (N,) labels.
        copies: number of extra copies per sample (0 = no augmentation).
        seed: random seed.
    Returns:
        (X_aug, y_aug) with N * (1 + copies) samples, shuffled.
    """
    rng = np.random.default_rng(seed)
    X_parts, y_parts = [X], [y]
    for _ in range(copies):
        X_parts.append(np.array([augment_sequence(s, rng) for s in X], dtype=np.float32))
        y_parts.append(y)
    X_all, y_all = np.concatenate(X_parts), np.concatenate(y_parts)
    order = rng.permutation(len(y_all))
    return X_all[order], y_all[order]


if __name__ == "__main__":
    # Quick summary of the dataset: python src/preprocess.py
    X, y, labels, paths = load_dataset()
    print(f"{len(y)} samples, shape {X.shape[1:]}, {len(labels)} signs\n")
    for i, label in enumerate(labels):
        own = sum(1 for p, c in zip(paths, y) if c == i and source_of(p) == config.SOURCE_OWN)
        inc = sum(1 for p, c in zip(paths, y) if c == i and source_of(p) == config.SOURCE_INCLUDE)
        print(f"  {label:12s} own: {own:4d}   include: {inc:4d}")
