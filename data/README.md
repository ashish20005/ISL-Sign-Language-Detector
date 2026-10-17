# data/ — training samples (keypoint sequences)

## Purpose
This folder holds the training examples for the **Recognition** stage. Each example is one sign, stored as the landmark vectors of 30 consecutive frames, not as video. Storing only numbers keeps the dataset small and is exactly what the LSTM model reads.

**The data itself is not stored in git** (see `.gitignore`). Only this README is. Each team member records their own samples locally, or we share the folder separately, e.g. on Google Drive.

## Layout
```
data/
├── hello/
│   ├── 0.npy            <- our own recording (from collect_data.py)
│   ├── 1.npy
│   └── include_0.npy    <- imported from the INCLUDE dataset (extract_from_videos.py)
├── thank_you/
├── ...
└── nothing/             <- "no sign" / idle samples
```
- Folder name = sign label. It must match a key in `signs.json`.
- File name prefix shows the source: a plain number is our recording, `include_<n>` is INCLUDE.

## File format
Each `.npy` file is a NumPy array of shape **(30, 126)**, type float32:
- 30 rows = 30 frames (`config.SEQ_LEN`)
- 126 columns = left hand 21 × (x, y, z), then right hand 21 × (x, y, z), normalised by `src/landmarks.py`; a missing hand is zeros.

Load one with: `np.load("data/hello/0.npy").shape  # (30, 126)`

## How data gets here
- Phase 2: `src/collect_data.py` (webcam recording)
- Phase 6: `src/extract_from_videos.py` (from `raw/` videos)
