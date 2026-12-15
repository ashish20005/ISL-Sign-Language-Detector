"""
Phase 3b: build and train the LSTM sign classifier.

Recognition stage:  Capture -> Landmarks -> [Recognition] -> Mapping -> Display

What an LSTM does (viva version): it reads the 30 frames one after another
and keeps a "memory" of what it has seen, so it can recognise a MOVEMENT,
not just a single hand shape.

Model:
    input (30, 126)
    LSTM(64, return_sequences=True)   reads every frame, passes its view on
    LSTM(128)                         summarises the whole sequence
    Dense(64, relu)                   combines the summary
    Dropout(0.3)                      randomly switches off neurons while training
                                      so the model doesn't memorise
    Dense(num_signs, softmax)         one probability per sign (they sum to 1)

Outputs:
    models/isl_lstm.keras   trained model (best validation accuracy)
    models/labels.json      label order, so output i means labels[i]
    models/split.json       which files were train / val / test
    reports/accuracy.png, reports/loss.png

Run:  .venv\\Scripts\\python src\\train.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # hide TensorFlow info spam

import numpy as np  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.preprocess import (augment_dataset, load_dataset, source_of,  # noqa: E402
                            split_dataset)
from src.translator import Translator  # noqa: E402


def build_model(num_classes, seq_len=config.SEQ_LEN, num_features=config.NUM_FEATURES):
    """
    Create the (untrained) LSTM model.

    Args:
        num_classes: number of signs (including 'nothing').
        seq_len: frames per sample (30).
        num_features: numbers per frame (126).
    Returns:
        compiled keras.Model; input (batch, seq_len, num_features),
        output (batch, num_classes) probabilities.
    """
    import keras
    from keras import layers

    model = keras.Sequential([
        keras.Input(shape=(seq_len, num_features)),
        layers.LSTM(64, return_sequences=True),
        layers.LSTM(128),
        layers.Dense(64, activation="relu"),
        layers.Dropout(config.DROPOUT),
        layers.Dense(num_classes, activation="softmax"),
    ], name="isl_lstm")
    model.compile(optimizer=keras.optimizers.Adam(config.LEARNING_RATE),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def accuracy_by_source(y_true, y_pred, paths):
    """
    Accuracy computed separately for our recordings and INCLUDE samples.

    Args:
        y_true, y_pred: (N,) int arrays of true and predicted class ids.
        paths: list of N file paths (source is read from the file name).
    Returns:
        dict like {"all": (acc, n), "own": (acc, n), "include": (acc, n)};
        a source with no samples is left out.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    result = {"all": (float(np.mean(y_true == y_pred)), len(y_true))}
    sources = np.array([source_of(p) for p in paths])
    for src in (config.SOURCE_OWN, config.SOURCE_INCLUDE):
        mask = sources == src
        if mask.any():
            result[src] = (float(np.mean(y_true[mask] == y_pred[mask])), int(mask.sum()))
    return result


def save_plots(history, reports_dir, prefix=""):
    """
    Save training-curve images.

    Args:
        history: dict from keras History.history (accuracy, val_accuracy, loss, val_loss).
        reports_dir: folder to write accuracy.png and loss.png into.
        prefix: added to the file names, e.g. "letters_" -> letters_accuracy.png,
            so a second model does not overwrite the LSTM's plots.
    Returns:
        list of the two saved Paths.
    """
    import matplotlib
    matplotlib.use("Agg")                 # draw to files, no window
    import matplotlib.pyplot as plt

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for metric, title in (("accuracy", "Accuracy"), ("loss", "Loss")):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(history[metric], label="training")
        ax.plot(history[f"val_{metric}"], label="validation")
        ax.set_xlabel("epoch")
        ax.set_ylabel(metric)
        ax.set_title(f"{title} per epoch")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = reports_dir / f"{prefix}{metric}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        saved.append(path)
    return saved


def parse_args(argv=None):
    """Command-line options (folders can be changed for testing)."""
    p = argparse.ArgumentParser(description="Train the ISL LSTM model.")
    p.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    p.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    p.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--augment", type=int, default=config.AUGMENT_COPIES,
                   help="augmented copies per training sample (0 = none)")
    p.add_argument("--tensorboard", action="store_true",
                   help="also write TensorBoard logs to logs/")
    return p.parse_args(argv)


def train(args):
    """
    Full training run: load -> split -> augment -> fit -> save.

    Args:
        args: Namespace from parse_args().
    Returns:
        dict of test accuracies from accuracy_by_source().
    """
    import keras
    keras.utils.set_random_seed(config.RANDOM_SEED)

    X, y, labels, paths = load_dataset(args.data_dir)
    Translator().check_labels(labels)          # fail now, not in the live app
    parts = split_dataset(X, y, paths)
    X_train, y_train, _ = parts["train"]
    X_val, y_val, _ = parts["val"]
    X_test, y_test, test_paths = parts["test"]
    print(f"Signs: {labels}")
    print(f"Samples  train {len(y_train)}  val {len(y_val)}  test {len(y_test)}")

    X_train, y_train = augment_dataset(X_train, y_train, copies=args.augment)
    print(f"After augmentation: {len(y_train)} training samples")

    n = len(labels)
    to_onehot = lambda v: keras.utils.to_categorical(v, n)  # noqa: E731

    args.models_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.models_dir / config.MODEL_PATH.name
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=config.EARLY_STOP_PATIENCE,
                                      restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(model_path, monitor="val_accuracy", save_best_only=True),
    ]
    if args.tensorboard:
        callbacks.append(keras.callbacks.TensorBoard(log_dir=str(config.ROOT_DIR / "logs")))

    model = build_model(n)
    model.summary()
    history = model.fit(X_train, to_onehot(y_train),
                        validation_data=(X_val, to_onehot(y_val)),
                        epochs=args.epochs, batch_size=args.batch_size,
                        callbacks=callbacks, verbose=2)

    # Save the label order and the split so evaluate.py uses the same test set
    with open(args.models_dir / config.LABELS_PATH.name, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)
    # Paths are stored relative to the data folder ("hello/3.npy") so the
    # file still works on a teammate's laptop.
    split = {name: [Path(p).relative_to(args.data_dir).as_posix() for p in parts[name][2]]
             for name in ("train", "val", "test")}
    with open(args.models_dir / config.SPLIT_PATH.name, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=1)
    plots = save_plots(history.history, args.reports_dir)

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    scores = accuracy_by_source(y_test, y_pred, test_paths)
    print("\nTest accuracy:")
    for src, (acc, count) in scores.items():
        print(f"  {src:8s} {acc * 100:6.2f}%   ({count} samples)")
    print(f"\nSaved model to {model_path}")
    print(f"Saved plots: {', '.join(str(p) for p in plots)}")
    print("Next: .venv\\Scripts\\python src\\evaluate.py")
    return scores


if __name__ == "__main__":
    train(parse_args())
