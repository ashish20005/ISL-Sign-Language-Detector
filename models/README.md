# models/ — trained model files

## Purpose
This folder holds the output of training, which is the **Recognition** stage. The real-time app loads these files to turn 30 frames of landmarks into a sign label.

## Contents (created in Phase 3 by `src/train.py`)
| File | One-line description |
|---|---|
| `isl_lstm.keras` | The trained LSTM model (Keras format). Input: (30, 126) sequence. Output: one probability per sign. |
| `labels.json` | The list of sign labels in the order of the model's outputs, so output 0 means `labels[0]`. |

The folder is empty until the model has been trained.
