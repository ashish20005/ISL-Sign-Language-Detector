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
5. **Language (LLM)**: a local LLM, **Gemma 4 E4B** run by **Ollama** on this computer, turns the raw English words into one natural sentence. It fixes fingerspelling mistakes (`WATR` → water) and ISL word order (`WATER WHERE` → "Where is the water?"). The LLM is not trained; it only gets instructions. English only for now; Malayalam still comes word by word from `signs.json`.
6. **Display**: the webcam feed is shown with the hand skeleton and a running sentence in both languages.

"Bilingual" means **bilingual output**. ISL is one sign language, so one model recognises the signs and the two languages come from `signs.json`.

## Setup (Windows)
Requires Python 3.12 (3.11 also works). From this folder:
```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest            # all tests should pass
```

**Optional: the sentence LLM.** Install [Ollama](https://ollama.com), then download the model once (about 9.6 GB):
```
ollama pull gemma4:e4b
```
Keep the Ollama app running. If it isn't running (or you start with `--no-llm`), the translator simply shows the raw words. To try another model, change `LLM_MODEL` in `config.py`.

## Step-by-step workflow
Run these from this folder.

**1. Check the set-up**
```
.venv\Scripts\python src\app.py --demo    # preview the app UI (no model needed; keys 1-5 add words)
.venv\Scripts\python src\render.py        # writes reports/render_test.png: check the Malayalam
.venv\Scripts\python src\landmarks.py     # webcam: hand skeletons + FPS, press q to quit
```
**2. Record training data** (about 30 samples per sign; use different people, lighting and backgrounds)

Easiest: start the website (`.venv\Scripts\python src\web_server.py`), open **Record**, pick a sign and press **Start recording**. Or use the terminal tool:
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
**4b. (Optional) Train the fingerspelling model** for letters A–Z and digits 1–9 from an image dataset (one folder per letter). This is a separate single-frame model; the LSTM is unchanged.
```
.venv\Scripts\python src\train_letters.py --images-dir C:\path\to\ISL\data --limit 50   # quick test
.venv\Scripts\python src\train_letters.py --images-dir C:\path\to\ISL\data              # full run
```
Output: `models/isl_letters.keras` plus `reports/letters_*`. Extracted landmarks are cached in `data_letters/` (not in git).
The website then offers **Spell mode**: hold a letter for about a second to add it, lower your hands for 1 s to end the word, and the spelled words appear as a subtitle at the bottom of the video.

**5. Run the live translator**
```
.venv\Scripts\python src\app.py           # q quit | c clear | space pause | s screenshot | t speak
```
Or as the **SignBridge website** in the browser (still offline, served from this computer). On the Translator page, **Start Camera** / **Start Translation** asks for a name and starts a new, empty translation that is recorded (a REC timer runs on the video). **Stop Translation** / **Stop Camera** saves it in `recordings/` under that name. The **History** list shows it by name, and a click plays the video with its English and Malayalam translations:
```
.venv\Scripts\python src\web_server.py      # opens http://localhost:8000
```
Training data can also be recorded in the website: the **Record** page saves the same `data/<sign>/<n>.npy` files as `collect_data.py`.
(The older, simpler Streamlit page still works: `.venv\Scripts\streamlit run src\web_app.py`.)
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
| extra | SignBridge website (`src/web_server.py` + `web/`) | done; live webcam run not yet verified |
| extra | Offline text-to-speech (`t` key) | done (English; Malayalam if a Windows ml-IN voice is installed) |

**Speed measured so far:** the model classifies one 30-frame sequence in about 1–4 ms on this laptop's CPU, so the frame rate depends mainly on the webcam and MediaPipe.

## Results
*Filled in after Phase 4. See `reports/metrics.md`.*

## Folder guide
| Folder / file | What it is |
|---|---|
| [`config.py`](config.py) | Every setting in one place: sequence length, sign list, paths, thresholds. |
| [`signs.json`](signs.json) | Sign label → English + Malayalam text. |
| [`web/`](web/README.md) | The SignBridge website page (HTML, CSS, JavaScript) served by `src/web_server.py`. |
| `.streamlit/config.toml` | Settings for the web version: no first-run email prompt, local-only, no usage stats. |
| [`src/`](src/README.md) | All program code. |
| [`tests/`](tests/README.md) | Automatic unit tests. |
| [`data/`](data/README.md) | Recorded training sequences (not in git). |
| [`raw/`](raw/README.md) | Downloaded dataset videos (not in git). |
| [`recordings/`](recordings/README.md) | Translator sessions saved by the website: video + timed translations (not in git). |
| [`models/`](models/README.md) | Trained model files. |
| [`reports/`](reports/README.md) | Plots and metrics for the report. |
| [`assets/`](assets/README.md) | Fonts. |
| `requirements.txt` | Exact library versions. |
| `CLAUDE.md` | Working notes for the AI coding assistant. |
