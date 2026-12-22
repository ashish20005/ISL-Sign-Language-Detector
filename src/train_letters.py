"""
Fingerspelling model: train a classifier for ISL letters (A-Z) and digits (1-9)
from a folder of still images.

This is a SECOND, separate model. The main LSTM (train.py) recognises
MOVING signs from 30 frames; a letter is a single hand SHAPE, so this model
looks at ONE frame (126 numbers) at a time.

Expected image folder (one sub-folder per letter, the folder name is the label):
    <images-dir>/A/0.jpg, <images-dir>/A/1.jpg, ... <images-dir>/9/1199.jpg

Two stages:
  1. Extract   every image -> mirrored -> LandmarkExtractor -> 126 numbers,
               exactly like a live webcam frame. Results are cached per letter in
               data_letters/<label>.npz, so a second run (or a run that was
               stopped half-way) skips letters that are already done.
               Images where MediaPipe finds no hand are skipped and counted.
  2. Train     70/15/15 stratified split -> augment training vectors ->
               small dense network -> save model, labels, plots, metrics.

Model (viva version: a plain "multi-layer perceptron"):
    input (126,)
    Dense(256, relu) + Dropout     learns combinations of finger positions
    Dense(128, relu) + Dropout
    Dense(num_letters, softmax)    one probability per letter

Your own recordings (optional, recommended):
    The image dataset shows ONE person's hands, so letters can fail for other
    people even at 99.9% test accuracy (C, P and Q did for us). Letters recorded
    on the website's Record page are saved in data_letters_own/<letter>/ (OWN_LETTERS_DIR)
    as 30-frame samples. Every frame with a hand becomes a training vector.
    Whole recordings go to train / val / test (every 5th to test, every 5th+3
    to val), so the "own recordings" test score is honest. Own training frames
    count OWN_LETTERS_REPEAT times, because there are far fewer of them.

Outputs:
    models/isl_letters.keras, models/letters_labels.json
    reports/letters_accuracy.png, reports/letters_loss.png,
    reports/letters_confusion_matrix.png, reports/letters_metrics.md

Malayalam (--language malayalam):
    The same model, trained on the Malayalam letter images in
    raw/malayalam_letters/ (config.MALAYALAM_LETTERS_DIR). It gets its own
    cache (data_letters_ml/), own recordings folder (data_letters_own_ml/),
    model (models/isl_letters_ml.keras, models/letters_ml_labels.json) and
    reports (reports/letters_ml_*), so the English model is never overwritten.

Run:
    .venv\\Scripts\\python src\\train_letters.py --images-dir C:\\path\\to\\ISL\\data
    .venv\\Scripts\\python src\\train_letters.py --language malayalam
    (add --limit 50 for a quick test with 50 images per letter)
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # hide TensorFlow info spam
os.environ.setdefault("GLOG_minloglevel", "2")       # hide MediaPipe info spam

import numpy as np  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

# One MediaPipe extractor per worker process (created by _init_worker).
_worker_extractor = None


# ======================================================================
# Stage 1: images -> landmark vectors
# ======================================================================

def list_images(images_dir, limit=None):
    """
    Find the images of every letter.

    Args:
        images_dir: folder with one sub-folder per label.
        limit: keep at most this many images per label (None = all).
    Returns:
        dict {label: [image Paths]}, labels in alphabetical order.
    Raises:
        ValueError if the folder has no images.
    """
    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        raise ValueError(f"Image folder not found: {images_dir}")
    found = {}
    for folder in sorted(p for p in images_dir.iterdir() if p.is_dir()):
        files = sorted(f for f in folder.iterdir()
                       if f.suffix.lower() in config.IMAGE_EXTENSIONS)
        if limit:
            files = files[:limit]
        if files:
            found[folder.name] = files
    if not found:
        raise ValueError(f"No images found in sub-folders of {images_dir}")
    return found


def _init_worker():
    """Start-up for each worker process: create its own MediaPipe extractor."""
    global _worker_extractor
    from src.landmarks import LandmarkExtractor
    # static_image_mode=True: every image is a separate photo, not a video frame
    _worker_extractor = LandmarkExtractor(static_image_mode=True)


def image_to_features(path):
    """
    Turn one image file into a 126-number vector (runs inside a worker).

    The image is mirrored first, the same as every webcam frame, so the
    left/right hand slots match the live app.

    Args:
        path: str or Path of the image.
    Returns:
        (126,) float32 vector, or None if the image can't be read or has no hand.
    """
    import cv2
    image = cv2.imread(str(path))
    if image is None:
        return None
    features, _ = _worker_extractor.process(cv2.flip(image, 1))
    if not np.any(features):           # no hand found
        return None
    return features


def extract_label(label, files, cache_dir, pool):
    """
    Extract (or load from the cache) the vectors for one letter.

    Args:
        label: letter name, e.g. "A".
        files: list of image Paths for that letter.
        cache_dir: folder for the <label>.npz cache files.
        pool: multiprocessing Pool that runs image_to_features.
    Returns:
        (features, kept_names, skipped): (N, 126) float32 array, list of the
        N image names that had a hand, and how many images were skipped.
    """
    cache_path = Path(cache_dir) / f"{label}.npz"
    source = str(Path(files[0]).parent.resolve())   # which folder these images came from
    if cache_path.exists():
        with np.load(cache_path) as cached:
            # Reuse the cache only if it was made from the same folder and number of images
            same = ("source" in cached and str(cached["source"]) == source
                    and int(cached["num_images"]) == len(files))
            if same:
                return cached["features"], list(cached["names"]), int(cached["skipped"])

    results = pool.map(image_to_features, [str(f) for f in files], chunksize=16)
    kept = [(f.name, r) for f, r in zip(files, results) if r is not None]
    features = (np.array([r for _, r in kept], dtype=np.float32) if kept
                else np.zeros((0, config.NUM_FEATURES), dtype=np.float32))
    names = [n for n, _ in kept]
    skipped = len(files) - len(kept)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, features=features, names=np.array(names),
                        num_images=len(files), skipped=skipped, source=source)
    return features, names, skipped


def extract_all(images_dir, cache_dir, limit=None, workers=8):
    """
    Stage 1 for every letter, with a progress line per letter.

    Args:
        images_dir: dataset folder (one sub-folder per label).
        cache_dir: where the .npz caches go.
        limit: max images per label (None = all).
        workers: number of parallel MediaPipe processes.
    Returns:
        (X, y, labels, names): (N, 126) float32, (N,) int class ids,
        list of labels, list of "label/image name" strings.
    """
    images = list_images(images_dir, limit)
    labels = list(images)
    X_parts, y_parts, names = [], [], []
    start = time.time()
    with Pool(workers, initializer=_init_worker) as pool:
        for class_id, label in enumerate(labels):
            t = time.time()
            feats, kept, skipped = extract_label(label, images[label], cache_dir, pool)
            X_parts.append(feats)
            y_parts.append(np.full(len(feats), class_id, dtype=np.int64))
            names += [f"{label}/{n}" for n in kept]
            print(f"  {label:4s} {len(feats):5d} with hands, {skipped:4d} skipped"
                  f"   ({time.time() - t:5.1f} s)", flush=True)
    print(f"Extraction finished in {(time.time() - start) / 60:.1f} min")
    return np.concatenate(X_parts), np.concatenate(y_parts), labels, names


def load_cache(cache_dir):
    """
    Stage 1 without the images: read the landmarks saved by an earlier
    extraction (the <label>.npz files). The caches are small and on GitHub,
    so anyone can retrain without downloading the image datasets.

    Args:
        cache_dir: folder with the <label>.npz cache files.
    Returns:
        (X, y, labels, names, skipped) like extract_all, plus the number of
        images that had no hand when the cache was made.
    Raises:
        ValueError if the folder has no cache files.
    """
    files = sorted(Path(cache_dir).glob("*.npz"))
    if not files:
        raise ValueError(f"No landmark cache (.npz files) in {cache_dir}")
    labels, X_parts, y_parts, names, skipped = [], [], [], [], 0
    for class_id, path in enumerate(files):
        with np.load(path) as cached:
            feats = cached["features"].reshape(-1, config.NUM_FEATURES).astype(np.float32)
            kept = [str(n) for n in cached["names"]]
            skipped += int(cached["skipped"])
        labels.append(path.stem)
        X_parts.append(feats)
        y_parts.append(np.full(len(feats), class_id, dtype=np.int64))
        names += [f"{path.stem}/{n}" for n in kept]
        print(f"  {path.stem:4s} {len(feats):5d} with hands (from the cache)", flush=True)
    return np.concatenate(X_parts), np.concatenate(y_parts), labels, names, skipped


# ======================================================================
# Stage 2: training
# ======================================================================

def mirror_vector(features):
    """
    Mirror one 126-number vector, as if the signer used the other hand.

    In a mirrored image x changes sign and MediaPipe calls the left hand
    "Right", so we negate every x and swap the left and right hand slots.

    Args:
        features: (126,) vector (hands only; pose is not used here).
    Returns:
        (126,) float32 vector.
    """
    points = np.array(features, dtype=np.float32).reshape(2, config.NUM_HAND_LANDMARKS, 3)
    points[..., 0] *= -1          # flip left <-> right in the picture
    points = points[::-1]         # left-hand slot <-> right-hand slot
    return points.reshape(-1).copy()


def augment_vector(features, rng):
    """
    Make one slightly changed copy of a single-frame vector.

    Changes: mirror (50% chance), scale 0.9-1.1, rotation +/-15 degrees,
    small random noise. A missing hand (zeros) stays exactly zero.

    Args:
        features: (126,) vector.
        rng: numpy.random.Generator.
    Returns:
        (126,) float32 vector.
    """
    if rng.random() < 0.5:
        features = mirror_vector(features)
    points = np.array(features, dtype=np.float32).reshape(-1, 3)
    present = np.any(points != 0, axis=1, keepdims=True)

    points = points * rng.uniform(0.9, 1.1)
    angle = np.deg2rad(rng.uniform(-15, 15))
    c, s = np.cos(angle), np.sin(angle)
    x, y = points[:, 0].copy(), points[:, 1].copy()
    points[:, 0] = c * x - s * y
    points[:, 1] = s * x + c * y
    points = points + rng.normal(0, 0.02, size=points.shape)
    points = points * present
    return points.reshape(-1).astype(np.float32)


def augment_vectors(X, y, copies, seed=config.RANDOM_SEED):
    """
    Originals plus `copies` augmented versions of every vector, shuffled.

    Args:
        X: (N, 126) training vectors (never the test set).
        y: (N,) class ids.
        copies: extra copies per vector (0 = none).
        seed: random seed.
    Returns:
        (X_aug, y_aug) with N * (1 + copies) rows.
    """
    rng = np.random.default_rng(seed)
    X_parts, y_parts = [X], [y]
    for _ in range(copies):
        X_parts.append(np.array([augment_vector(v, rng) for v in X], dtype=np.float32))
        y_parts.append(y)
    X_all, y_all = np.concatenate(X_parts), np.concatenate(y_parts)
    order = rng.permutation(len(y_all))
    return X_all[order], y_all[order]


def drop_empty_labels(X, y, labels, names):
    """
    Remove labels that have no vectors at all and renumber the rest.

    Some dataset classes, such as the Malayalam "Nothing" folder, show no hand,
    so MediaPipe finds nothing in any of their images.

    Args:
        X: (N, 126) vectors.  y: (N,) class ids.  labels: label strings.
        names: N "label/image" strings.
    Returns:
        (X, y, labels, names, dropped): X and names unchanged (they have no rows
        of the dropped labels), y renumbered to the kept labels, dropped = list
        of the removed label strings.
    """
    counts = np.bincount(y, minlength=len(labels))
    keep = [i for i, c in enumerate(counts) if c > 0]
    dropped = [labels[i] for i, c in enumerate(counts) if c == 0]
    if not dropped:
        return X, y, labels, names, []
    new_id = np.full(len(labels), -1, dtype=np.int64)
    new_id[keep] = np.arange(len(keep))
    return X, new_id[y], [labels[i] for i in keep], names, dropped


def load_own_letters(own_dir, labels):
    """
    Load your own letter recordings (Record page) as single-frame vectors.

    Each file data_letters_own/<letter>/<n>.npy is (SEQ_LEN, 126). Frames with
    no hand are dropped. A whole file goes to ONE part, so frames of the same
    recording are never both trained on and tested on: with 5 or more files,
    file 4, 9, 14, ... -> test, 3, 8, 13, ... -> val, the rest -> train;
    with fewer, all go to train.

    Args:
        own_dir: the data_letters_own/ folder (may not exist).
        labels: label strings in model order; other folders are ignored.
    Returns:
        dict {"train": (X, y, names), "val": (...), "test": (...)};
        X is (N, 126) float32, y (N,) class ids, names "own/<letter>/<file>#<frame>".
    """
    parts = {name: ([], [], []) for name in ("train", "val", "test")}
    for class_id, label in enumerate(labels):
        folder = Path(own_dir) / label
        if not folder.is_dir():
            continue
        files = sorted((f for f in folder.glob("*.npy") if f.stem.isdigit()),
                       key=lambda f: int(f.stem))
        for k, path in enumerate(files):
            part = "train"
            if len(files) >= 5:
                part = {4: "test", 3: "val"}.get(k % 5, "train")
            frames = np.load(path).reshape(-1, config.NUM_FEATURES)[:, :2 * config.HAND_FEATURES]
            X, y, names = parts[part]
            for i, frame in enumerate(frames):
                if np.any(frame):                  # skip frames with no hand
                    X.append(frame.astype(np.float32))
                    y.append(class_id)
                    names.append(f"own/{label}/{path.name}#{i}")
    width = 2 * config.HAND_FEATURES
    return {name: (np.array(X, dtype=np.float32).reshape(-1, width),
                   np.array(y, dtype=np.int64), names)
            for name, (X, y, names) in parts.items()}


def build_letters_model(num_classes, num_features=config.NUM_FEATURES):
    """
    Create the (untrained) dense network for single-frame letters.

    Args:
        num_classes: number of letters/digits.
        num_features: numbers per frame (126).
    Returns:
        compiled keras.Model; input (batch, 126) -> output (batch, num_classes).
    """
    import keras
    from keras import layers

    model = keras.Sequential([
        keras.Input(shape=(num_features,)),
        layers.Dense(256, activation="relu"),
        layers.Dropout(config.DROPOUT),
        layers.Dense(128, activation="relu"),
        layers.Dropout(config.DROPOUT),
        layers.Dense(num_classes, activation="softmax"),
    ], name="isl_letters")
    model.compile(optimizer=keras.optimizers.Adam(config.LEARNING_RATE),
                  loss="sparse_categorical_crossentropy",   # y = class ids, no one-hot needed
                  metrics=["accuracy"])
    return model


def write_metrics(path, labels, y_true, y_pred, skipped, total_images, own=None,
                  language="english"):
    """
    Write a short Markdown report of the test results.

    Args:
        path: output .md file.
        labels: list of label strings.
        y_true, y_pred: (N,) test class ids.
        skipped: images with no detected hand.
        total_images: images looked at.
        own: (y_true, y_pred) on the test part of your own recordings, or None.
        language: "english" or "malayalam", for the report title.
    Returns:
        the overall test accuracy (float).
    """
    from sklearn.metrics import classification_report

    accuracy = float(np.mean(y_true == y_pred))
    report = classification_report(y_true, y_pred, labels=range(len(labels)),
                                   target_names=labels, digits=3, zero_division=0)
    title = ("Fingerspelling model, Malayalam letters" if language == "malayalam"
             else "Fingerspelling model (letters + digits)")
    text = (
        f"# {title} - test results\n\n"
        f"- Images: {total_images}, no hand found (skipped): {skipped} "
        f"({skipped / max(total_images, 1) * 100:.1f}%)\n"
        f"- Test samples: {len(y_true)}\n"
        f"- **Test accuracy: {accuracy * 100:.2f}%**\n\n"
        "Note: the split is random per image. If the dataset's images of one letter\n"
        "come from the same few people/videos, this accuracy is optimistic; check\n"
        "it live with the webcam.\n\n"
        "```\n" + report + "```\n"
    )
    if own is not None and len(own[0]):
        own_true, own_pred = own
        own_acc = float(np.mean(own_true == own_pred))
        lines = []
        for class_id in sorted(set(own_true.tolist())):
            mask = own_true == class_id
            wrong = [labels[p] for p in own_pred[mask] if p != class_id]
            common = max(set(wrong), key=wrong.count) if wrong else "-"
            lines.append(f"| {labels[class_id]} | {int(mask.sum())} | "
                         f"{np.mean(own_pred[mask] == class_id) * 100:.0f}% | {common} |")
        text += (
            "\n## Your own recordings (Record page)\n\n"
            "Frames from recordings that were NOT used for training: the honest\n"
            "check of how well the letters work on your hands.\n\n"
            f"- Frames: {len(own_true)}\n"
            f"- **Accuracy: {own_acc * 100:.2f}%**\n\n"
            "| Letter | Frames | Correct | Most often mistaken for |\n|---|---|---|---|\n"
            + "\n".join(lines) + "\n"
        )
    Path(path).write_text(text, encoding="utf-8")
    return accuracy


def parse_args(argv=None):
    """Command-line options."""
    p = argparse.ArgumentParser(description="Train the ISL letters/digits model from images.")
    p.add_argument("--language", choices=sorted(config.LETTER_LANGUAGES), default="english",
                   help="which letters: english (A-Z, 1-9) or malayalam; sets the default "
                        "folders and the model/report file names")
    p.add_argument("--images-dir", type=Path, default=None,
                   help="dataset folder with one sub-folder per letter "
                        "(default depends on --language)")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--own-dir", type=Path, default=None,
                   help="your own letter recordings from the Record page")
    p.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    p.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    p.add_argument("--limit", type=int, default=None,
                   help="use at most this many images per letter (quick test)")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1),
                   help="parallel MediaPipe processes (each uses ~300 MB RAM)")
    p.add_argument("--epochs", type=int, default=config.LETTERS_EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.LETTERS_BATCH_SIZE)
    p.add_argument("--augment", type=int, default=config.LETTERS_AUGMENT_COPIES)
    p.add_argument("--from-cache", action="store_true",
                   help="train from the saved landmarks only (no images needed); "
                        "used automatically when the image folder is missing")
    p.add_argument("--extract-only", action="store_true",
                   help="only build the landmark cache, don't train")
    args = p.parse_args(argv)
    defaults = config.LETTER_LANGUAGES[args.language]
    for name in ("images_dir", "cache_dir", "own_dir"):
        if getattr(args, name) is None:
            setattr(args, name, defaults[name])
    args.model_name = defaults["model_path"].name
    args.labels_name = defaults["labels_path"].name
    args.report_prefix = defaults["report_prefix"]
    return args


def train_letters(args):
    """
    Full run: extract -> split -> augment -> fit -> save -> test.

    Args:
        args: Namespace from parse_args().
    Returns:
        test accuracy (float), or None with --extract-only.
    """
    if config.USE_POSE:
        # mirror_vector() and the live Spell mode expect hands only (126 numbers)
        raise SystemExit("train_letters.py needs config.USE_POSE = False (hands only).")
    if args.from_cache or not Path(args.images_dir).is_dir():
        # No images on this computer (they are not on GitHub): use the saved landmarks
        print(f"[{args.language}] Loading the saved landmarks from {args.cache_dir} "
              f"(images not used)...")
        X, y, labels, names, skipped = load_cache(args.cache_dir)
        total_images = len(y) + skipped
    else:
        print(f"[{args.language}] Extracting hand landmarks from {args.images_dir} "
              f"with {args.workers} workers...")
        X, y, labels, names = extract_all(args.images_dir, args.cache_dir,
                                          args.limit, args.workers)
        total_images = sum(len(v) for v in list_images(args.images_dir, args.limit).values())
        skipped = total_images - len(y)
    print(f"{len(y)} usable images, {skipped} skipped (no hand), {len(labels)} labels")
    if args.extract_only:
        return None

    import keras
    from sklearn.metrics import confusion_matrix

    from src.evaluate import save_confusion_matrix
    from src.preprocess import split_dataset
    from src.train import save_plots

    keras.utils.set_random_seed(config.RANDOM_SEED)
    X, y, labels, names, dropped = drop_empty_labels(X, y, labels, names)
    if dropped:
        print(f"Left out (no image with a detected hand): {', '.join(dropped)}. "
              "A landmark model can't learn 'no hand'; the live app already treats it as a gap.")
    counts = np.bincount(y, minlength=len(labels))
    too_few = [f"{labels[i]} ({c})" for i, c in enumerate(counts) if c < 7]
    if too_few:
        raise SystemExit("Every letter needs at least 7 images with a detected hand to split "
                         f"70/15/15. Too few: {', '.join(too_few)}. Use a bigger --limit.")
    parts = split_dataset(X, y, names)
    X_train, y_train, _ = parts["train"]
    X_val, y_val, _ = parts["val"]
    X_test, y_test, _ = parts["test"]
    print(f"Samples  train {len(y_train)}  val {len(y_val)}  test {len(y_test)}")
    own = load_own_letters(args.own_dir, labels)
    own_X_train, own_y_train, _ = own["train"]
    own_X_test, own_y_test, _ = own["test"]
    if len(own_y_train):
        print(f"Own recordings ({args.own_dir}): train {len(own_y_train)} frames "
              f"(x{config.OWN_LETTERS_REPEAT}), val {len(own['val'][1])}, test {len(own_y_test)}")
        X_train = np.concatenate([X_train] + [own_X_train] * config.OWN_LETTERS_REPEAT)
        y_train = np.concatenate([y_train] + [own_y_train] * config.OWN_LETTERS_REPEAT)
        X_val = np.concatenate([X_val, own["val"][0]])
        y_val = np.concatenate([y_val, own["val"][1]])
    else:
        print(f"No own letter recordings in {args.own_dir} (optional; see the Record page).")
    X_train, y_train = augment_vectors(X_train, y_train, args.augment)
    print(f"After augmentation: {len(y_train)} training samples")

    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.models_dir / args.model_name
    prefix = args.report_prefix
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy",
                                      patience=config.EARLY_STOP_PATIENCE,
                                      restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(model_path, monitor="val_accuracy",
                                        save_best_only=True),
    ]
    model = build_letters_model(len(labels))
    model.summary()
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=args.epochs, batch_size=args.batch_size,
                        callbacks=callbacks, verbose=2)

    with open(args.models_dir / args.labels_name, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)
    save_plots(history.history, args.reports_dir, prefix=prefix)

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    cm = confusion_matrix(y_test, y_pred, labels=range(len(labels)))
    save_confusion_matrix(cm, labels, args.reports_dir / f"{prefix}confusion_matrix.png")
    own_result = None
    if len(own_y_test):
        own_pred = np.argmax(model.predict(own_X_test, verbose=0), axis=1)
        own_result = (own_y_test, own_pred)
    accuracy = write_metrics(args.reports_dir / f"{prefix}metrics.md", labels,
                             y_test, y_pred, skipped, total_images, own_result,
                             language=args.language)
    print(f"\nTest accuracy: {accuracy * 100:.2f}%  ({len(y_test)} images)")
    if own_result is not None:
        print(f"Own recordings test accuracy: {np.mean(own_pred == own_y_test) * 100:.2f}% "
              f"({len(own_y_test)} frames)")
    print(f"Saved model to {model_path}")
    print(f"Reports in {args.reports_dir} ({prefix}*.png, {prefix}metrics.md)")
    return accuracy


if __name__ == "__main__":
    # The guard is required on Windows: worker processes re-import this file.
    train_letters(parse_args())
