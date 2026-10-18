# Bilingual ISL Translator

A real-time, fully **offline** desktop app. It watches a person signing **Indian Sign Language (ISL)** through a normal laptop webcam and shows the meaning on screen in **English and Malayalam**.

Final-year B.Tech project, Department of Information Technology, Rajagiri School of Engineering & Technology (RSET).
**Team:** Abel Philip Thomas, Kevin George, Ashish Mathew Joemon, Gokul Sreejit. **Guide:** Dr Saritha S.

## How it works

```
 ┌──────────┐   ┌─────────────┐   ┌──────────────┐   ┌───────────┐   ┌───────────┐
 │ Capture  │──>│ Landmarks   │──>│ Recognition  │──>│ Mapping   │──>│ Display   │
 │ OpenCV   │   │ MediaPipe   │   │ LSTM model   │   │ signs.json│   │ OpenCV +  │
 │ webcam   │   │ 126 numbers │   │ 30 frames -> │   │ label ->  │   │ Pillow    │
 │ frame    │   │ per frame   │   │ one sign     │   │ EN + ML   │   │ subtitles │
 └──────────┘   └─────────────┘   └──────────────┘   └───────────┘   └───────────┘
```

1. **Capture**: OpenCV reads frames from the webcam.
2. **Landmarks**: MediaPipe finds 21 points on each hand. We make the points relative to the wrist and scale them by hand size, giving 2 × 21 × 3 = **126 numbers** per frame.
3. **Recognition**: an LSTM neural network looks at the last **30 frames** and decides which sign was made.
4. **Mapping**: `signs.json` gives the English and Malayalam text for that sign.
5. **Display**: the webcam feed is shown with the hand skeleton and a running sentence in both languages.

"Bilingual" means **bilingual output**. ISL is one sign language, so one model recognises the signs and the two languages come from `signs.json`.

## Setup (Windows)
Requires Python 3.12 (3.11 also works). From this folder:
```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest            # all tests should pass
```

## Step-by-step workflow
Run these from this folder.

**1. Check the set-up**
```
.venv\Scripts\python src\app.py --demo    # preview the app UI (no model needed; keys 1-5 add words)
.venv\Scripts\python src\render.py        # writes reports/render_test.png: check the Malayalam
.venv\Scripts\python src\landmarks.py     # webcam: hand skeletons + FPS, press q to quit
```
**2. Record training data** (about 30 samples per sign; use different people, lighting and backgrounds)
```
.venv\Scripts\python src\collect_data.py --signs hello thank_you yes no
.venv\Scripts\python src\collect_data.py --signs nothing --sequences 40
```
For `nothing`, rest your hands, scratch your head, move randomly, or step out of view.

**3. (Optional) Add INCLUDE videos** placed in `raw/include/` (see [`raw/README.md`](raw/README.md))
```
.venv\Scripts\python src\extract_from_videos.py --list
.venv\Scripts\python src\extract_from_videos.py --words hello water food doctor
```
**4. Train and evaluate**
```
.venv\Scripts\python src\preprocess.py    # how many samples per sign
.venv\Scripts\python src\train.py         # model -> models/, curves -> reports/
.venv\Scripts\python src\evaluate.py      # reports/metrics.md + confusion matrix
```
**5. Run the live translator**
```
.venv\Scripts\python src\app.py           # q quit | c clear | space pause | s screenshot | t speak
```
Then run `evaluate.py` again to add the live FPS to `reports/metrics.md`.

To add a new sign, add it to `SIGNS` in `config.py` and to `signs.json` (English + Malayalam), record it, and retrain.

## Project status
| Phase | What | Status |
|---|---|---|
| 1 | Config, landmarks, translator, Malayalam rendering, tests | done |
| 2 | Guided data recording (`collect_data.py`) | code done; recording needs the team |
| 3 | Preprocessing + LSTM training | done (tested on synthetic data) |
| 4 | Evaluation + metrics report | done (tested on synthetic data) |
| 5 | Real-time app with prediction smoothing | code done; needs a trained model + webcam |
| 6 | Import INCLUDE dataset videos | code done; needs the downloaded videos |
| extra | Offline text-to-speech (`t` key) | done (English; Malayalam if a Windows ml-IN voice is installed) |

**Speed measured so far:** the model classifies one 30-frame sequence in about 1–4 ms on this laptop's CPU, so the frame rate depends mainly on the webcam and MediaPipe.

## Results
*Filled in after Phase 4. See `reports/metrics.md`.*

## Folder guide
| Folder / file | What it is |
|---|---|
| [`config.py`](config.py) | Every setting in one place: sequence length, sign list, paths, thresholds. |
| [`signs.json`](signs.json) | Sign label → English + Malayalam text. |
| [`src/`](src/README.md) | All program code. |
| [`tests/`](tests/README.md) | Automatic unit tests. |
| [`data/`](data/README.md) | Recorded training sequences (not in git). |
| [`raw/`](raw/README.md) | Downloaded dataset videos (not in git). |
| [`models/`](models/README.md) | Trained model files. |
| [`reports/`](reports/README.md) | Plots and metrics for the report. |
| [`assets/`](assets/README.md) | Fonts. |
| `requirements.txt` | Exact library versions. |
| `CLAUDE.md` | Working notes for the AI coding assistant. |
