# reports/ — results for the project report

## Purpose
Plots and numbers that show how well the system works, ready to paste into our report and viva slides. Training, evaluation and the live app write these files automatically.

## Contents
| File | One-line description | Created by |
|---|---|---|
| `render_test.png` | Sample English and Malayalam text, used to check that Malayalam renders correctly. | `src/render.py` |
| `accuracy.png`, `loss.png` | Training and validation accuracy and loss per epoch. The two lines staying close means the model isn't just memorising. | `src/train.py` |
| `confusion_matrix.png` | Rows = true sign, columns = predicted sign. Numbers off the diagonal are mistakes, showing which signs get confused. | `src/evaluate.py` |
| `metrics.md` | Accuracy (overall, our recordings, INCLUDE), precision/recall/F1 per sign, inference time and live FPS. | `src/evaluate.py` |
| `app_fps.json` | Average FPS of the last live-app session. `evaluate.py` adds it to `metrics.md`. | `src/app.py` (on quit) |
| `screenshots/` | Screenshots taken with `s` in the live app, for the report. | `src/app.py` |
