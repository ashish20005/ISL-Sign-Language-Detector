# CLAUDE.md — working notes for Claude Code

Real-time, offline desktop app: Indian Sign Language (webcam) -> English + Malayalam text.
Final-year B.Tech project, Dept. of IT, RSET. Team: Abel Philip Thomas, Kevin George,
Ashish Mathew Joemon, Gokul Sreejit. Guide: Dr Saritha S.

## Fixed design (do not change without asking the team)
Pipeline: Capture (OpenCV) -> Landmarks (MediaPipe, 2 x 21 x 3 = 126 features/frame,
zeros for a missing hand) -> Recognition (Keras LSTM over 30 frames) -> Mapping
(`signs.json`) -> Display (OpenCV window, Pillow for Malayalam text).
Python only, fully offline, normal webcam, CPU only, target >= 15 FPS.
"Bilingual" = bilingual OUTPUT. One ISL model; Malayalam comes from `signs.json`.

## Environment
- Python 3.12 venv in `.venv/` (3.11 was not installed; 3.12 works for both libraries).
- `mediapipe==0.10.21` (has the `mp.solutions` API), `tensorflow==2.18.0`, `numpy<2`.
- Use only `opencv-contrib-python` (MediaPipe's dependency); never also `opencv-python`.
- Malayalam shaping on Windows: Pillow's raqm needs FriBiDi; `assets/fribidi/libfribidi-0.dll`
  is loaded by `src/render.py` before PIL imports. Verified: raqm True, conjuncts render correctly.
- Network here is slow/unstable: use `pip --timeout 30 --retries 10 --resume-retries 20`.
- Run tests: `.venv\Scripts\python -m pytest`

## Conventions
- All constants live in `config.py`. Never hard-code paths or sizes in modules.
- Frames are always mirrored (`cv2.flip(frame, 1)`) before `LandmarkExtractor.process()`,
  including frames from imported videos, so left/right hand slots stay consistent.
- Data format: `data/<label>/<n>.npy` (own recordings) or `data/<label>/include_<n>.npy`
  (INCLUDE import), each of shape (SEQ_LEN, NUM_FEATURES) = (30, 126).
- Every function has a docstring. Every folder has a README.md listing every file,
  function and class (what it does, inputs, output, who calls it). Update the README
  in the same step as any code change; recheck all READMEs at the end of each phase.
- Readers are students explaining the code in a viva: simple, commented code.
- Webcam steps are run by the user; ask them for the output.
- Commit after each working phase. Never commit `data/` or `raw/`.

- Inference: use `model.predict_on_batch(x)` (~1-4 ms). Calling `model(x)` directly is
  ~200-400 ms with Keras 3 + TF 2.18 on this CPU.
- train/evaluate take `--data-dir/--models-dir/--reports-dir`; dry-run on synthetic data
  in the scratchpad, never in the real `data/` / `models/`.

## Phases (all code written; 71 tests pass)
1. Scaffold, config, landmarks, translator, Malayalam rendering, tests  <- done, verified
2. `collect_data.py` (guided recording)          <- code done; team must record
3. `preprocess.py` + `train.py`                  <- done, verified end-to-end on synthetic data
4. `evaluate.py` + `reports/metrics.md`          <- done, verified on synthetic data
5. `app.py` real-time app (smoothing unit-tested) <- code done; needs a model + webcam run
6. `extract_from_videos.py` (INCLUDE import)     <- code done; verified on a synthetic video
Not yet verified by the user: live webcam (`src/landmarks.py`, `collect_data.py`, `app.py`).
Extra: offline TTS in `src/speech.py` (Windows System.Speech via PowerShell; only English
voices installed here, so Malayalam is spoken only if an ml-IN voice exists). 74 tests.
Optional later: ISL-CSLTR sentence-level signing (stretch goal).
