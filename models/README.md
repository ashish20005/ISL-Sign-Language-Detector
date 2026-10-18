# models/ — trained model files

## Purpose
This folder holds the output of training, which is the **Recognition** stage. The real-time app (`src/app.py`) and the evaluation (`src/evaluate.py`) load these files.

## Contents (created by `src/train.py`)
| File | One-line description |
|---|---|
| `isl_lstm.keras` | The trained LSTM model (Keras format). Input: a (30, 126) sequence. Output: one probability per sign. It is the version with the best validation accuracy. |
| `labels.json` | The sign labels in the order of the model's outputs, so output `i` means `labels[i]`. |
| `split.json` | Which sample files were used for train, validation and test, as paths relative to `data/` (e.g. `"hello/3.npy"`). `evaluate.py` uses the same test files, so the results are honest. |

The folder is empty until you run `.venv\Scripts\python src\train.py`. Retrain whenever you add samples or signs, and commit the new model if the team should use it.
