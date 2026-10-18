# src/ — the program code

## Purpose
All the Python code for the translator lives here. Each file is one stage of the pipeline, or a tool that prepares data or the model for it:

```
Capture  ->  Landmarks  ->  Recognition  ->  Mapping  ->  Display
(OpenCV)    landmarks.py    LSTM model      translator.py  render.py
                            (train.py)
                └──────────── all tied together live in app.py ────────────┘
```
Tools: `collect_data.py` records samples, `extract_from_videos.py` imports dataset videos, `preprocess.py` + `train.py` build the model, `evaluate.py` measures it.

## Contents
| File | One-line description |
|---|---|
| `__init__.py` | Empty file that makes `src` a Python package so files can `import src.landmarks`. |
| `landmarks.py` | Turns one webcam frame into a 126-number feature vector using MediaPipe Hands. |
| `collect_data.py` | Guided webcam recording of training samples into `data/<sign>/<n>.npy`. |
| `extract_from_videos.py` | Turns dataset videos (e.g. INCLUDE) into samples in the same format. |
| `preprocess.py` | Loads all samples, splits 70/15/15 and augments the training data. |
| `train.py` | Builds and trains the LSTM; saves the model, the label order, the split and plots. |
| `evaluate.py` | Accuracy, precision/recall/F1, confusion matrix and speed; writes `reports/metrics.md`. |
| `translator.py` | Looks up the English and Malayalam text for a sign label in `signs.json`. |
| `render.py` | Draws English and Malayalam text on OpenCV frames with Pillow, because OpenCV can't draw Malayalam. |
| `app.py` | The real-time translator: webcam → sign → bilingual subtitles. |
| `speech.py` | Optional offline text-to-speech of the sentence, using the voices built into Windows. |

## How to run (from the `isl-translator/` folder)
```
.venv\Scripts\python src\landmarks.py                         # webcam check: skeletons + FPS
.venv\Scripts\python src\collect_data.py --signs hello water   # record samples
.venv\Scripts\python src\extract_from_videos.py --list         # see words in raw/include
.venv\Scripts\python src\extract_from_videos.py --words hello water
.venv\Scripts\python src\preprocess.py                         # dataset summary
.venv\Scripts\python src\train.py                              # train the model
.venv\Scripts\python src\evaluate.py                           # results -> reports/
.venv\Scripts\python src\app.py                                # live translator
```

---

## `landmarks.py` (Landmarks stage)
MediaPipe finds up to two hands and gives 21 points per hand, each with x, y, z. We always output **126 numbers per frame**: the left hand's 63, then the right hand's 63. A hand that isn't visible is all zeros, so the length never changes.

**Normalisation** (why the model works anywhere in the frame): we move every point so the wrist is at (0, 0, 0), then divide by the distance from the wrist to the middle-finger knuckle. The same hand shape then gives the same numbers whether it is near or far, left or right in the frame.

**Mirroring rule:** frames must be flipped with `cv2.flip(frame, 1)` before `process()`. MediaPipe's left/right labels assume a mirror (selfie) view, so every file feeds frames the same way: recording, the app and video import.

| Function / class | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `normalise_hand(points)` | Moves the wrist to the origin and scales by hand size. | `points`: (21, 3) array | (21, 3) float32 array (zeros if hand size is 0) | `build_feature_vector`, tests |
| `normalise_pose(points)` | Same idea for body points: origin between the shoulders, scaled by shoulder width. Only used if `config.USE_POSE` is on. | `points`: (33, 3) pose array | (7, 3) float32 array | `build_feature_vector` |
| `build_feature_vector(left_hand, right_hand, pose)` | Normalises each hand, fills missing hands with zeros and joins them into one vector. The small inner helper `hand_part(hand)` does this for one hand. | each hand: (21, 3) array or `None`; `pose`: (33, 3) or `None` | (126,) float32 vector | `LandmarkExtractor.process`, tests |
| `hand_coverage(sequence)` | Fraction of frames in which any hand was seen, used to reject bad samples. | (T, 126) array | float 0.0–1.0 | `collect_data.py`, `extract_from_videos.py`, tests |
| `_landmarks_to_array(landmark_list)` | Internal helper: MediaPipe landmark object → NumPy array. | MediaPipe landmark list | (N, 3) array | `LandmarkExtractor.process` |
| `class LandmarkExtractor` | Wraps MediaPipe so the rest of the code only sees NumPy vectors. Use it with `with LandmarkExtractor() as ex:`. | `static_image_mode`: bool (False for video) | object | `collect_data.py`, `app.py`, `extract_from_videos.py`, `__main__` demo |
| `LandmarkExtractor.process(frame_bgr)` | Runs MediaPipe on one frame and builds the feature vector. | `frame_bgr`: mirrored BGR image (H, W, 3) | `(features, results)`: (126,) vector and a dict of raw MediaPipe results | same as above |
| `LandmarkExtractor.draw(frame_bgr, results)` | Draws the hand skeletons onto the frame. | BGR image, `results` from `process` | nothing; edits the frame in place | `collect_data.py`, `app.py`, demo |
| `LandmarkExtractor.hands_detected(features)` | Counts how many hands are in a feature vector (0, 1 or 2). | (126,) vector | int | demo, tests |
| `LandmarkExtractor.close()` | Frees MediaPipe resources. It is called automatically at the end of a `with` block. | none | none | `__exit__`, `collect_data.py` |

---

## `collect_data.py` (recording training data)
Shows the webcam with "Get ready: HELLO — sample 4/30" and a countdown, then records 30 frames (a red bar shows while recording) and saves them as `data/<sign>/<n>.npy`. Numbering continues from the highest existing file, so it never overwrites and you can resume later. A sample of a real sign where hands were visible in under 50% of frames is thrown away and re-recorded. The `nothing` class is exempt, because "no hands" is valid for it. Keys: `q` quits, `p` pauses.

| Function / class | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `next_sample_index(sign_dir)` | Next free number for a recording; ignores `include_*` files. | `sign_dir`: Path | int | `Recorder.run`, tests |
| `parse_args(argv)` | Reads `--signs`, `--sequences`, `--seq-len`, `--camera` and `--data-dir`. | list of str or None | `argparse.Namespace` | `main`, tests |
| `_overlay(frame, lines, bar_color)` | Draws a coloured bar with text lines (English or Malayalam) at the top. | BGR image; list of `(text, colour, is_malayalam)` | new BGR image | `Recorder` methods |
| `class Recorder(args)` | Owns the webcam, the extractor and the recording loop. | Namespace | object | `main` |
| `Recorder._read()` | Grabs one mirrored frame, gets its landmarks and draws the skeleton. | none | `(frame, features)` | other `Recorder` methods |
| `Recorder._handle_keys()` | Handles `q` (quit) and `p` (pause until `p` again). | none | none; sets `self.quit` | `countdown`, `record_one` |
| `Recorder.countdown(sign, sample_no, total, seconds)` | Live preview with "Get ready" text in English and Malayalam. | str, int, int, seconds | none | `run` |
| `Recorder.record_one(sign, sample_no, total)` | Records `seq_len` frames of landmarks. | str, int, int | (30, 126) array, or None if the user quit | `run` |
| `Recorder.run()` | Loops over signs and samples, checks hand coverage, saves files and prints a summary. | none | none | `main` |
| `main(argv)` | Entry point. | list of str or None | none | command line |

---

## `extract_from_videos.py` (importing INCLUDE or any video dataset)
It walks a folder of videos where **the folder name is the sign** (e.g. `raw/include/Greetings/1. Hello/*.MOV` → label `hello`). Each video goes through the same `landmarks.py`, with frames mirrored like the webcam. The idle frames at the start and end are cut off. A video is skipped if hands appear in under 50% of its frames. The rest is resampled to exactly 30 frames and saved as `data/<label>/include_<n>.npy`.

**Resampling:** we take 30 evenly spaced moments in the video. When a moment falls between two frames, we blend them, but only if the hand is present in both. Blending a real hand with a missing one (zeros) would make a fake, shrunken hand, so in that case we take the nearest frame instead.

| Function | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `normalise_name(name)` | Cleans a folder name or typed word into a label: `"12. Thank you"` → `"thank_you"`. | str | str | `find_word_folders`, `parse_mapping`, `main`, tests |
| `parse_mapping(pairs)` | Reads `--map "dataset word=our_label"` options. | list of str or None | dict | `main`, tests |
| `find_word_folders(root)` | Finds every folder containing videos and groups the videos by word. | Path | dict {word: [video Paths]} | `main`, tests |
| `trim_idle(sequence)` | Removes the hand-less frames at the start and end. | (T, 126) array | (T', 126) array | `main`, tests |
| `_blocks(num_features)` | Column ranges for left hand, right hand and (pose). | int | list of (start, end) | `resample_sequence` |
| `resample_sequence(sequence, seq_len)` | Stretches or squeezes any length to exactly 30 frames, as described above. | (T, 126) array, int | (30, 126) float32 | `main`, tests |
| `next_include_index(sign_dir)` | Next free number for `include_<n>.npy`. | Path | int | `main`, tests |
| `video_to_sequence(path, extractor)` | Reads every frame (shrunk to 640 px wide and mirrored) and extracts landmarks. | Path, `LandmarkExtractor` | (T, 126) array or None | `main` |
| `parse_args(argv)` | Reads `--src`, `--words`, `--map`, `--dest`, `--min-coverage`, `--limit` and `--list`. | list of str or None | Namespace | `main` |
| `main(argv)` | Lists words, or imports the chosen words and prints a summary table. | list of str or None | none | command line |

---

## `preprocess.py` (preparing data for training)
| Function | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `source_of(path)` | `"own"` for `3.npy`, `"include"` for `include_3.npy`. | path | str | `train.accuracy_by_source`, `__main__`, tests |
| `discover_labels(data_dir)` | Lists, in alphabetical order, the sign folders that contain samples. Position in the list = class id. | Path | list of str | `load_dataset`, tests |
| `load_dataset(data_dir, labels)` | Reads every sample and checks its shape. | Path, list or None | `(X (N,30,126), y (N,), labels, paths)` | `train.py`, `__main__`, tests |
| `load_files(paths, labels)` | Loads a specific list of files, e.g. the saved test split. | list of paths, list of labels | `(X, y)` | `evaluate.py`, tests |
| `split_dataset(X, y, paths, ...)` | Stratified 70/15/15 split with a fixed seed, so it is the same every time. Each class needs 7 or more samples. The inner helper `pick(ids)` selects the samples for one part. | arrays + paths | dict `{"train"/"val"/"test": (X, y, paths)}` | `train.py`, tests |
| `_as_points(sequence)` | Reshapes (30, 126) into (30, 42, 3) so each row is one point. | array | array | `augment_sequence` |
| `augment_sequence(sequence, rng)` | One changed copy: scale ±10%, rotation ±15°, small noise, time shift ±3 frames. Missing hands stay zero. | (30, 126) array, NumPy random generator | (30, 126) float32 | `augment_dataset`, tests |
| `augment_dataset(X, y, copies, seed)` | Originals plus `copies` augmented versions, shuffled. **Training data only.** | arrays, int, int | `(X_aug, y_aug)` | `train.py`, tests |

---

## `train.py` (Recognition stage: building the model)
**What an LSTM is:** a neural network layer that reads the 30 frames one at a time and keeps a "memory" of what it has seen. That lets it recognise a *movement*, not just one hand shape.
Model: `LSTM(64, sequences) → LSTM(128) → Dense(64, relu) → Dropout(0.3) → Dense(num_signs, softmax)`. The softmax output gives one probability per sign, and they add up to 1. Training uses Adam with categorical cross-entropy. EarlyStopping stops when validation accuracy hasn't improved for 20 epochs and keeps the best weights. ModelCheckpoint saves the best model.

| Function | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `build_model(num_classes, seq_len, num_features)` | Creates and compiles the LSTM. | int, int, int | Keras model: input (batch, 30, 126) → (batch, num_classes) | `train`, tests |
| `accuracy_by_source(y_true, y_pred, paths)` | Accuracy for all samples, our recordings only, and INCLUDE only. | arrays of class ids, list of paths | dict `{"all"/"own"/"include": (accuracy, count)}` | `train`, `evaluate.py`, tests |
| `save_plots(history, reports_dir)` | Saves `accuracy.png` and `loss.png` (training vs validation per epoch). | dict, Path | list of Paths | `train` |
| `parse_args(argv)` | `--data-dir`, `--models-dir`, `--reports-dir`, `--epochs`, `--batch-size`, `--augment`, `--tensorboard`. | list or None | Namespace | `__main__` |
| `train(args)` | Load → check translations → split → augment → fit → save the model, `labels.json`, `split.json` and plots → print test accuracy. | Namespace | dict of test accuracies | `__main__` |

---

## `evaluate.py` (measuring results)
It uses the exact test files listed in `models/split.json`, which the model has never seen. **Precision** answers: when the model says "water", how often is it right? **Recall** answers: of all real "water" signs, how many did it catch? **F1** combines both into one number.

| Function | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `load_artifacts(models_dir, data_dir)` | Loads the model, labels and test set; exits with a clear message if there's no model. | Path, Path | `(model, labels, X_test, y_test, test_paths)` | `evaluate` |
| `measure_inference_ms(model, sample, repeats)` | Average time to classify one sequence, using the same call as the app. | model, (30, 126) array, int | float ms | `evaluate` |
| `save_confusion_matrix(cm, labels, path)` | Grid image: rows are the true sign, columns the predicted sign, with counts. | (C, C) array, list, Path | Path | `evaluate` |
| `build_report(scores, per_class, labels, inference_ms, app_fps, n_test)` | Writes the Markdown results summary. | see docstring | str | `evaluate` |
| `parse_args(argv)` | `--data-dir`, `--models-dir`, `--reports-dir`. | list or None | Namespace | `__main__` |
| `evaluate(args)` | Runs everything and writes `confusion_matrix.png` and `metrics.md`. | Namespace | dict of accuracies | `__main__` |

---

## `translator.py` (Mapping stage)
The model only outputs labels such as `thank_you`. This file turns a label into `("Thank you", "നന്ദി")` using `signs.json`.

| Function / class | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `class MissingSignError` | Error raised when a label has no entry in `signs.json`. | message | exception | `Translator` |
| `class Translator(json_path)` | Loads `signs.json` and checks every entry has both `en` and `ml`. | `json_path`: path (default `config.SIGNS_JSON`) | object; raises `ValueError` on a bad entry | `app.py`, `train.py`, `collect_data.py`, `extract_from_videos.py`, tests |
| `Translator.translate(label)` | Gives the two translations of one sign. | `label`: str | `(english, malayalam)`; raises `MissingSignError` | `app.py`, `collect_data.py`, tests |
| `Translator.check_labels(labels)` | Checks at start-up that every label has a translation, so a mistake fails early. | list of str | nothing; raises `MissingSignError` listing all missing labels | `app.py`, `train.py`, `collect_data.py`, tests |

---

## `render.py` (Display helper)
`cv2.putText` only knows basic English letters, so Malayalam would show as `?????`. We convert the frame to a Pillow image, draw text with the **Noto Sans Malayalam** font, then convert it back.

Malayalam also needs **text shaping**: letters combine into conjuncts (ന + ് + ദ → ന്ദ) and vowel signs change position. Pillow only does this when its **raqm** engine is available. On Windows that engine needs the bundled `assets/fribidi/libfribidi-0.dll` (see `assets/README.md`).

| Function | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `_enable_fribidi()` | On Windows, makes the bundled FriBiDi DLL findable so Pillow can switch on raqm. It runs once, before Pillow's font module is imported. | none | none | `render.py` itself, at import |
| `check_shaping()` | Reports whether Pillow can shape Malayalam properly. | none | bool | `_layout_engine`, `__main__` |
| `_layout_engine()` | Picks raqm if available, otherwise basic layout with a warning. | none | Pillow layout constant | `get_font` |
| `get_font(size, malayalam)` | Loads and caches a font: Malayalam, or a Latin system font for English. | `size`: int px; `malayalam`: bool | Pillow font | `draw_lines`, tests |
| `draw_text(frame_bgr, text, position, size, color, malayalam, background, padding)` | Draws one line of text. | BGR image; str; (x, y); int; (B, G, R); bool; (B, G, R) or None; int | new BGR image | tests |
| `draw_lines(frame_bgr, lines, background, padding)` | Draws many lines with only one image conversion, which keeps the app fast. | BGR image; list of `(text, (x, y), size, color, malayalam)` | new BGR image | `app.draw_ui`, `collect_data._overlay`, `draw_text`, `__main__` |
| `_bgr_to_rgb(color)` | Swaps the colour order from OpenCV's BGR to Pillow's RGB. | (B, G, R) | (R, G, B) | `draw_lines` |

---

## `app.py` (the live translator)
On every frame it captures and mirrors the image, extracts landmarks and adds them to a **sliding window** of the last 30 frames. Once the window is full, the LSTM predicts every 2nd frame, which saves CPU. The **smoother** decides whether a sign is accepted, the translator gives both languages, and the screen shows the feed, the skeleton, the current sign with its confidence, the FPS, and two subtitle lines. Keys: `q` quit, `c` clear the sentence, `space` pause, `s` screenshot (saved to `reports/screenshots/`), `t` speak the sentence aloud. On quit it saves the average FPS to `reports/app_fps.json` for the report.

**Demo mode** (`--demo`): previews the full UI (webcam, skeletons, FPS, bilingual subtitles) without a trained model. Nothing is recognised; keys `1`–`5` add the sample words hello, thank you, water, help and doctor, so you can see the subtitles, `c`, `t` and `s` working.

**Smoothing rules** (why words don't flicker or repeat): a sign is accepted only if (1) its confidence is at least 0.8, (2) it won 5 predictions in a row, (3) it isn't `nothing`, and (4) it isn't the same as the last accepted word. Holding `nothing` (hands down) for a moment clears rule 4, so a word can be signed twice on purpose.

| Function / class | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `class PredictionSmoother(labels, threshold, stable, idle_label)` | Applies the four smoothing rules above. | label list, float, int, str | object | `run`, tests |
| `PredictionSmoother.update(probabilities)` | Feeds one model output. | (num_classes,) array | `(accepted label or None, current label, confidence)` | `run`, tests |
| `PredictionSmoother.reset()` | Forgets the streak and the last word. | none | none | `run` (on `c`/`space`), tests |
| `class SentenceBuffer(max_words)` | Keeps the running sentence in both languages. | int | object | `run`, tests |
| `SentenceBuffer.add(english, malayalam)` / `.clear()` | Adds a word or empties the sentence. | str, str | none | `run`, tests |
| `SentenceBuffer.lines()` | The two subtitle lines, showing only the last 7 words. | none | `(english_line, malayalam_line)` | `run`, tests |
| `class FpsCounter(smoothing)` | Measures frames per second. | float | object | `run`, tests |
| `FpsCounter.tick()` / `.average()` | Smoothed current FPS, and the overall average for the report. | none | float | `run`, tests |
| `draw_ui(frame, current, confidence, sentence, fps, paused, window_fill, demo)` | Draws the status bar and the subtitle bar. | BGR image, str, float, (str, str), float, bool, int, bool | new BGR image | `run` |
| `parse_args(argv)` | `--camera`, `--threshold`, `--stable`, `--models-dir`, `--demo`. | list or None | Namespace | `__main__` |
| `DEMO_WORDS` | The 5 sample words that keys 1–5 add in demo mode. | constant list | — | `run` |
| `run(args)` | The main webcam loop described above. | Namespace | none | `__main__` |

---

## `speech.py` (optional text-to-speech)
It speaks the sentence with the speech engine built into Windows (System.Speech, the same voices as Narrator), called through PowerShell. It works offline and needs no extra packages. The text is passed through stdin as UTF-8, so quotes or Malayalam letters can't break the command. Speaking runs in a separate process, so the video never freezes. Windows normally only has English voices, so only English is spoken. If a Malayalam (`ml-IN`) voice is installed, Malayalam is spoken afterwards automatically. On other operating systems speech is simply turned off.

| Function / class | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `build_command(culture)` | The PowerShell command that speaks stdin text with a voice of that language. | str, e.g. `"en-US"` | list of str | `_start_chain`, tests |
| `installed_cultures()` | Languages of the installed Windows voices. | none | set of str | `Speaker.__init__` |
| `class Speaker` | Detects voices; `enabled` / `malayalam` say what is possible. | none | object | `app.run`, `__main__`, tests |
| `Speaker.say(english, malayalam)` | Starts speaking without blocking; ignored while already speaking. | str, str | bool (started or not) | `app.run` (key `t`), tests |
| `Speaker.is_busy()` | True while still speaking. | none | bool | `say`, tests |
| `Speaker.stop()` | Stops speaking (when the app quits). | none | none | `app.run` |
| `_start_chain(jobs)` | Runs the languages one after another in a background process. | list of (culture, text) | `subprocess.Popen` | `Speaker.say` |

**Run (sound check):** `.venv\Scripts\python src\speech.py`
