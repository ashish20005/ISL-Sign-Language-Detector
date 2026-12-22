# CLAUDE.md — working notes for Claude Code

Real-time, offline desktop app: Indian Sign Language (webcam) -> English + Malayalam text.
Final-year B.Tech project, Dept. of IT, RSET. Team: Abel Philip Thomas, Kevin George,
Ashish Mathew Joemon, Gokul Sreejit. Guide: Dr Saritha S.

## Fixed design (do not change without asking the team)
Pipeline: Capture (OpenCV) -> Landmarks (MediaPipe, 2 x 21 x 3 = 126 features/frame,
zeros for a missing hand) -> Recognition (Keras LSTM over 30 frames) -> Mapping
(`signs.json`) -> Language (local LLM via Ollama, EN + ML sentence; optional) ->
Display (OpenCV window, Pillow for Malayalam text).
Python only, fully offline, normal webcam, CPU only, target >= 15 FPS.
"Bilingual" = bilingual OUTPUT. One ISL model; Malayalam comes from the LLM, else `signs.json`.

## Environment
- Python 3.12 venv in `.venv/` (3.11 was not installed; 3.12 works for both libraries).
- `mediapipe==0.10.21` (has the `mp.solutions` API), `tensorflow==2.18.0`, `numpy<2`.
- Use only `opencv-contrib-python` (MediaPipe's dependency); never also `opencv-python`.
- Malayalam shaping on Windows: Pillow's raqm needs FriBiDi; `assets/fribidi/libfribidi-0.dll`
  is loaded by `src/render.py` before PIL imports. Verified: raqm True, conjuncts render correctly.
- `streamlit==1.60.0` (web version `src/web_app.py`). Newer Streamlit needs protobuf>=5 and a plain
  `pip install streamlit` also pulls numpy 2 -> breaks MediaPipe. Install with numpy/protobuf pinned.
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
- Commit after each working phase. Never commit `data/` or `raw/`. The letter landmark caches
  (`data_letters/`, `data_letters_ml/`) and own letter recordings (`data_letters_own*/`) ARE committed
  (user's request 2026-12-22, ~14 MB); train_letters.py trains from them when raw/ is missing (`load_cache`, --from-cache).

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
voices installed here, so Malayalam is spoken only if an ml-IN voice exists).
Extra: Streamlit web version `src/web_app.py` (local-only, reuses app.py logic).
Extra: SignBridge website `src/web_server.py` + `web/` (stdlib http.server on 127.0.0.1:8000,
newest-frame video via /frame.jpg?after=id on a canvas (MJPEG lagged) + JSON polling;
single live loop like app.py (skeleton drawn on the frame it came from; a 2-thread version made it trail the hand);
LatestFrameReader (newest frame only, no driver queue) + full_speed_on_windows(): Windows 11 EcoQoS throttled the
background server onto E-cores (MediaPipe 12 ms -> 88-300 ms). Page shows FPS + camera-to-page delay;
Record page (Engine.record_frame) = collect_data.py rules/format, recorded in the live loop; user's chosen way to record. page is plain HTML/CSS/JS, no CDN). Main web version. 126 tests.
Hands: MIN_HAND_DETECTION_CONFIDENCE 0.7 (0.5 detected lips/face as hands; 0.7 = 0 fakes on a real clip,
real hands kept; 0.65 still 3 fakes). Don't lower it; size/face-ratio filters were tested and too fragile.
Extra: `src/train_letters.py` = separate single-frame MLP for letters A-Z + digits 1-9 from an
image dataset (user's copy: 35 folders x 1200 jpgs, ~128x128). Same LandmarkExtractor
(static_image_mode, mirrored); ~97% of images get a hand; 8 worker processes (16 GB RAM);
cache in data_letters/. Trained: 99.95% random-split test acc (optimistic; Q only 381/1200 detected).
Website Spell mode: src/speller.py (hold 0.8 s = add letter; once per hold; no-hand gaps < RELEASE_SECONDS
0.25 s are tracking dropouts and ignored; >= 0.25 s = hand lowered (repeat allowed); hand in view with no confident letter
>= RELAX_SECONDS 0.4 s also releases (user report: repeats didn't work by lowering); Repeat letter button (spell/repeat); 1 s = end word;
Space/Backspace keep last_added so a held letter isn't re-added; interrupt() when spelling resumes) + Engine.mode "spell"/"words"
(spell default when only the letters model exists) + spell bar at the bottom of the video. Verified by
feeding dataset images through Engine.spell_frame ("HELLO WATER ISL2" with a dropped frame per letter); live webcam spelling NOT yet run by user.
Not in app.py (desktop) yet.
C/P/Q not recognised live (user report 2026-12-21). Checked offline: NOT handedness (training already mirrors),
model robust to +-30 deg tilt; dataset = ONE signer/background, P and Q are overlapping two-hand signs (Q: MediaPipe
finds 1 hand max; E's one hand alone = C). "Try each hand alone" fallback rejected: 35% confident-wrong.
Fix: Record page can record letters ("letter:C" -> data_letters_own/C/<n>.npy, committed); train_letters.py
--own-dir adds them (whole files split train/val/test, train x OWN_LETTERS_REPEAT) and reports own-test accuracy.
Spell mode shows a debug line (letter_debug: top 3 + hand slots).
Named translations: Start Camera/Start Translation -> name dialog -> session/start {name} (clean_name;
server clears sentence+speller, translating=True; translating is False by default). Stop Translation or
Stop Camera -> _end_session -> saved under the name. Each new translation starts empty (user's request).
Session recording (website): starts with a named translation (Translator page / toolbar, NOT the Record page) -> browser
MediaRecorder films an off-screen canvas fed by videoLoop (webm; REC timer top right); Engine.session
collects translations with time t (_remember); stop_camera ends it (+ finishes a spelled word); page
uploads raw video to POST /api/session/stop (X-Session-Id, streamed to <id>.part) -> src/recordings.py
saves <id>.webm/.jpg/.json in recordings/ (gitignored). History sidebar = recordings; click -> <dialog>
player (synced captions, seek list; Infinity-duration fix via currentTime=1e101). Served with Range.
Verified end-to-end in headless Chrome with a fake cv2.VideoCapture (scratchpad e2e harness).
Extra (team asked, 2026-12-21): LLM sentence step `src/llm.py` between Mapping and Display.
Gemma 4 E4B (`gemma4:e4b`) via local Ollama (127.0.0.1:11434, stdlib urllib, no new pip package),
NOT trained, prompt only. BILINGUAL since 2026-12-21: one request -> JSON {"en","ml"} (Ollama
"format" schema REPLY_FORMAT); PROMPTS[english] for signs/English letters, PROMPTS[malayalam] for
Malayalam-letter script (fixes joined letters: അമമ->അമ്മ, നനദി->നന്ദി). Cache key (language, words);
Engine.llm_language(); items carry "lang"; recordings save english/malayalam = LLM, signed/signed_ml =
raw; a field without Malayalam script or too long -> that line keeps raw words. Gemma live: ~0.4 s,
19 s first load; weak spots seen: "നനദി സഹായം" left word by word, "നലലത" -> "happy". Malayalam letters: zip
config.MALAYALAM_LETTERS_ZIP (C:\Users\ashis\Downloads\image_data_2.zip) unzipped to
raw/malayalam_letters/<letter>/<n>.jpg, 60 classes x 200 (incl. Nothing/Space/R).
`train_letters.py --language malayalam` (config.LETTER_LANGUAGES) -> separate cache data_letters_ml/,
own dir data_letters_own_ml/, models/isl_letters_ml.keras + letters_ml_labels.json, reports/letters_ml_*.
11,056/12,000 images have a hand; Nothing has none -> dropped by drop_empty_labels(); Ii 13, Irr 43.
Full run 2026-12-21: 99.82% test (1659 imgs, 59 classes, 41 epochs); Ii 1/2, Sha/Shha/Irr ~92-97%. In Spell mode (2026-12-21): Engine.letter_models per language, set_letters_language, POST /api/letters; Speller keeps words as label lists (word_tokens/current_tokens; words/current = writer.script); MalayalamWriter + malayalam_letters.json (unsure: E_ Ee_ U_ Uu_ null; In/Ill/Ilh/R chillu + Irr=ഋ are guesses, ask team); Record page letter_ml:<label> -> data_letters_own_ml/. SentenceRefiner = background
thread, newest request wins, cache; raw words shown until ready / if Ollama down / --no-llm.
Page shows "Signed: <raw words of the chosen language>" under the sentence + LLM status.
Each prompt has a single-word rule + example (a 3B model turned "WATR" into a question without it).
Answers > 2*words+LLM_EXTRA_WORDS are rejected. gemma4:e4b pulled + tested live; 250 tests.
Optional later: ISL-CSLTR sentence-level signing (stretch goal).
