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

## Phases
1. Scaffold, config, landmarks, translator, Malayalam rendering, tests  <- done
2. `collect_data.py` (guided recording)
3. `preprocess.py` + `train.py`
4. `evaluate.py` + `reports/metrics.md`
5. `app.py` real-time app (smoothing logic unit-tested)
6. `extract_from_videos.py` (INCLUDE import), separate own vs INCLUDE accuracy
