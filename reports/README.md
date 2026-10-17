# reports/ — results for the project report

## Purpose
Plots and numbers that show how well the system works, ready to paste into our report and viva slides. Training and evaluation write these files automatically.

## Contents
| File | One-line description | Created by |
|---|---|---|
| `render_test.png` | Sample English and Malayalam text, used to check that Malayalam renders correctly. | `src/render.py` (Phase 1) |
| `accuracy.png`, `loss.png` | Training and validation accuracy and loss per epoch. | `src/train.py` (Phase 3) |
| `confusion_matrix.png` | Which signs get confused with which. | `src/evaluate.py` (Phase 4) |
| `metrics.md` | Accuracy, precision/recall/F1 per sign, inference time and FPS. | `src/evaluate.py` (Phase 4) |
