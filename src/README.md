# src/ — the program code

## Purpose
All the Python code for the translator lives here. Each file is one stage of the pipeline, or a tool that prepares data or the model for it:

```
Capture  ->  Landmarks  ->  Recognition  ->  Mapping  ->  Language  ->  Display
(OpenCV)    landmarks.py    LSTM model      translator.py  llm.py       render.py
                            (train.py)                    (Gemma 4 E4B,
                                                           via Ollama)
                └──────────── all tied together live in app.py / web_server.py ────────────┘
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
| `train_letters.py` | Trains a separate single-frame model for letters A–Z and digits 1–9 from an image dataset; `--language malayalam` trains the Malayalam letter model instead (separate files). |
| `speller.py` | Spell mode: turns letter predictions into words (hold a letter to add it, lower your hands to end the word). English letters, or Malayalam letters written in Malayalam script (`malayalam_letters.json`). |
| `recordings.py` | Saves, lists and deletes recorded translator sessions (video + timed translations) in `recordings/`. |
| `evaluate.py` | Accuracy, precision/recall/F1, confusion matrix and speed; writes `reports/metrics.md`. |
| `translator.py` | Looks up the English and Malayalam text for a sign label in `signs.json`. |
| `llm.py` | Language stage: a local LLM (Gemma 4 E4B in Ollama) turns the raw words into one natural sentence in English and Malayalam. |
| `render.py` | Draws English and Malayalam text on OpenCV frames with Pillow, because OpenCV can't draw Malayalam. |
| `app.py` | The real-time translator: webcam → sign → bilingual subtitles. |
| `web_app.py` | The same translator as a local web page (Streamlit), for showing it in a browser. |
| `web_server.py` | The SignBridge website: serves `web/` and runs the same pipeline behind it (main web version). |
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
.venv\Scripts\streamlit run src\web_app.py                     # same, as a simple Streamlit page
.venv\Scripts\python src\web_server.py                         # same, as the SignBridge website
```

---

## `landmarks.py` (Landmarks stage)
MediaPipe finds up to two hands and gives 21 points per hand, each with x, y, z. We always output **126 numbers per frame**: the left hand's 63, then the right hand's 63. A hand that isn't visible is all zeros, so the length never changes.

**Normalisation** (why the model works anywhere in the frame): we move every point so the wrist is at (0, 0, 0), then divide by the distance from the wrist to the middle-finger knuckle. The same hand shape then gives the same numbers whether it is near or far, left or right in the frame.

**No fake hands on the face:** MediaPipe must be 70% sure (`config.MIN_HAND_DETECTION_CONFIDENCE = 0.7`, default 0.5) before it starts tracking a new hand. At 0.5 it sometimes "found" a hand on the lips or face; on a 20 s webcam clip that gave 15 fake hands at 0.5, 3 at 0.65 and 0 at 0.7, while real hands at signing distance were kept. Once a real hand is found, tracking follows it anywhere, also in front of the mouth. Fake hands matter because they become features and would spoil training data.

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
| `save_plots(history, reports_dir, prefix)` | Saves `accuracy.png` and `loss.png` (training vs validation per epoch). `prefix` (e.g. `"letters_"`) is added to the file names. | dict, Path, str | list of Paths | `train`, `train_letters.py` |
| `parse_args(argv)` | `--data-dir`, `--models-dir`, `--reports-dir`, `--epochs`, `--batch-size`, `--augment`, `--tensorboard`. | list or None | Namespace | `__main__` |
| `train(args)` | Load → check translations → split → augment → fit → save the model, `labels.json`, `split.json` and plots → print test accuracy. | Namespace | dict of test accuracies | `__main__` |

---

## `train_letters.py` (fingerspelling model: letters A–Z and digits 1–9 from images)
This is a **second, separate model**. The LSTM above recognises *moving* signs from 30 frames. A letter is one hand *shape*, so this model looks at **one frame**, which is 126 numbers. The image dataset has one folder per label (`A/`, `B/`, … `9/`).

1. **Extract:** each image is mirrored and passed through the same `LandmarkExtractor` as the webcam, using `static_image_mode=True`. Several worker processes run in parallel. The results are cached per label in `data_letters/<label>.npz`, so a stopped or repeated run skips labels that are already done (the cache is reused only if it came from the same folder and the same number of images). Images with no detected hand are skipped and counted. **The caches are on GitHub** (the images are not): when the image folder is missing, or with `--from-cache`, `load_cache` reads them instead, so the models can be retrained right after cloning.
2. **Train:** a stratified 70/15/15 split, then augmentation of the training vectors (mirror, scale, rotate, noise), then a dense network: `Dense(256) → Dropout → Dense(128) → Dropout → Dense(num_labels, softmax)`.

Outputs: `models/isl_letters.keras`, `models/letters_labels.json`, `reports/letters_accuracy.png`, `letters_loss.png`, `letters_confusion_matrix.png` and `letters_metrics.md`.

| Function | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `list_images(images_dir, limit)` | Finds the images in each label folder, in alphabetical order. | Path, int or None | dict {label: [Paths]} | `extract_all`, `train_letters`, tests |
| `_init_worker()` | Creates one MediaPipe extractor inside each worker process. | none | none | `Pool` in `extract_all` |
| `image_to_features(path)` | Image → mirrored → 126 numbers; `None` if there's no hand. | path | (126,) float32 or None | worker processes |
| `extract_label(label, files, cache_dir, pool)` | Extracts one label, or loads it from the cache if the source folder and image count match. | str, list, Path, Pool | `(features, names, skipped)` | `extract_all` |
| `extract_all(images_dir, cache_dir, limit, workers)` | Stage 1 for every label, printing progress. | Path, Path, int, int | `(X (N,126), y, labels, names)` | `train_letters` |
| `load_cache(cache_dir)` | Stage 1 without images: reads the saved `<label>.npz` landmarks, in the same label order as the image folders. | Path | `(X, y, labels, names, skipped)`; `ValueError` if there are none | `train_letters`, tests |
| `mirror_vector(features)` | Mirrors a frame: negates x and swaps the left and right hand slots. | (126,) | (126,) | `augment_vector`, tests |
| `augment_vector(features, rng)` | One changed copy: 50% mirrored, scale ±10%, rotation ±15° and noise. A missing hand stays zero. | (126,), Generator | (126,) | `augment_vectors`, tests |
| `augment_vectors(X, y, copies, seed)` | Originals plus augmented copies, shuffled. **Training data only.** | arrays, int, int | `(X_aug, y_aug)` | `train_letters`, tests |
| `drop_empty_labels(X, y, labels, names)` | Removes labels with no hand found in any image (e.g. Malayalam `Nothing`) and renumbers the class ids. | arrays, label list, names | `(X, y, labels, names, dropped)` | `train_letters`, tests |
| `load_own_letters(own_dir, labels)` | Loads your own letter recordings (Record page, `data_letters_own/<letter>/<n>.npy`) as single-frame vectors (frames without a hand dropped). Whole recordings go to one part: with 5+ files, every 5th → test, the one before → val, the rest → train. | Path, label list | dict `{"train"/"val"/"test": (X, y, names)}` | `train_letters`, tests |
| `build_letters_model(num_classes, num_features)` | Creates and compiles the dense network. | int, int | Keras model: (batch, 126) → (batch, num_classes) | `train_letters`, tests |
| `write_metrics(path, labels, y_true, y_pred, skipped, total_images, own, language)` | Writes `letters_metrics.md` (`letters_ml_metrics.md` for Malayalam; `language` sets the title) with accuracy and per-letter precision, recall and F1, plus (if `own` is given) the accuracy on your own held-out recordings per letter. | see docstring | accuracy (float) | `train_letters` |
| `parse_args(argv)` | `--images-dir`, `--cache-dir`, `--own-dir`, `--models-dir`, `--reports-dir`, `--limit`, `--workers`, `--epochs`, `--batch-size`, `--augment`, `--from-cache`, `--extract-only`. | list or None | Namespace | `__main__` |
| `train_letters(args)` | `--language` (`config.LETTER_LANGUAGES`) picks the default folders and model/report names. Extract → drop labels with no hand → split → add own recordings (train ×`OWN_LETTERS_REPEAT`, val, test) → augment → fit → save → test (dataset and own recordings). | Namespace | test accuracy, or None with `--extract-only` | `__main__` |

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
On every frame it captures and mirrors the image, extracts landmarks and adds them to a **sliding window** of the last 30 frames. Once the window is full, the LSTM predicts every 2nd frame, which saves CPU. The **smoother** decides whether a sign is accepted, the translator gives both languages, the LLM (`llm.py`) turns the English words into a sentence in the background (raw words until it is ready, or with `--no-llm`), and the screen shows the feed, the skeleton, the current sign with its confidence, the FPS, and two subtitle lines. Keys: `q` quit, `c` clear the sentence, `space` pause, `s` screenshot (saved to `reports/screenshots/`), `t` speak the sentence aloud. On quit it saves the average FPS to `reports/app_fps.json` for the report.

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
| `SentenceBuffer.recent_english()` | The English words on screen (last 7) as a list, for the LLM (which writes both subtitle lines from them). | none | list of str | `run` |
| `class FpsCounter(smoothing)` | Measures frames per second. | float | object | `run`, tests |
| `FpsCounter.tick()` / `.average()` | Smoothed current FPS, and the overall average for the report. | none | float | `run`, tests |
| `draw_ui(frame, current, confidence, sentence, fps, paused, window_fill, demo)` | Draws the status bar and the subtitle bar. | BGR image, str, float, (str, str), float, bool, int, bool | new BGR image | `run` |
| `parse_args(argv)` | `--camera`, `--threshold`, `--stable`, `--models-dir`, `--no-llm`, `--demo`. | list or None | Namespace | `__main__` |
| `DEMO_WORDS` | The 5 sample words that keys 1–5 add in demo mode. | constant list | — | `run` |
| `run(args)` | The main webcam loop described above. | Namespace | none | `__main__` |

---

## `web_app.py` (the live translator as a web page)
The same pipeline as `app.py`, shown in a browser page made with **Streamlit**. It reuses `PredictionSmoother`, `SentenceBuffer`, `FpsCounter` and `DEMO_WORDS` from `app.py`. It still runs fully offline: `streamlit run` starts a small web server on this computer (http://localhost:8501; settings in `.streamlit/config.toml`), the webcam is read here with OpenCV, and the page only displays the result. The browser can show Malayalam text by itself, so the subtitles are plain HTML (no Pillow). The video frame only gets the hand skeleton.

Sidebar: **Start camera** toggle, camera index, confidence threshold and stable-predictions sliders, **Clear**, **Speak**. If `models/` has no trained model, the page runs in **demo mode** and shows buttons that add the sample words. Streamlit reruns the whole script whenever a control changes, so the sentence and the smoother are kept in `st.session_state`, and the translator, model and speaker are loaded once with `st.cache_resource`. Switching the camera off stops the loop and frees the webcam. Don't run it while `app.py` is open, because only one program can use the webcam at a time.

**Run:** `.venv\Scripts\streamlit run src\web_app.py`

| Function | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `status_text(current, confidence, window_fill, demo)` | The status line (collecting / waiting / sign + %). | str or None, float, int, bool | `(text, is_good)` | `main`, tests |
| `subtitles_html(english, malayalam)` | HTML for the two subtitle lines, with the text escaped. | str, str | str | `main`, tests |
| `load_model(models_dir)` | Loads the LSTM and `labels.json` if present. | path | `(model, labels)`, or `(None, config.SIGNS)` for demo | `main`, tests |
| `PAGE_CSS` | Styles for the status box and subtitles. | constant str | — | `main` |
| `main()` | Builds the page and runs the webcam loop while the camera is on. | none | none | `streamlit run` |

---

## `llm.py` (Language stage: words → a sentence in English and Malayalam)
The models only give raw words: ISL order without "is/the/a" (`WATER WHERE`), fingerspelling mistakes (`WATR`), and Malayalam letters that don't join into a correct word (`അമമ` instead of `അമ്മ`, `നനദി` instead of `നന്ദി`, because consonant clusters can't be spelled yet). A local LLM fixes all of these and writes **one sentence in both languages**, as JSON `{"en": ..., "ml": ...}`:
* English words (Words mode, English letters): `["HELO", "MY", "NAM", "KEVIN"]` → "Hello, my name is Kevin." / "ഹലോ, എന്റെ പേര് കെവിൻ."
* Malayalam letters: `["വെളളം", "എവിടെ"]` → "വെള്ളം എവിടെയാണ്?" / "Where is the water?"

The model is **Gemma 4 E4B** (`config.LLM_MODEL = "gemma4:e4b"`), run by **Ollama** on this computer, so it stays offline. It is **not trained**: it is used as it is, with the instructions in `PROMPTS` (one per input language: rules + a few examples). Ollama forces the answer into the JSON shape `REPLY_FORMAT`.

Setup once: install Ollama, then `ollama pull gemma4:e4b` (about 9.6 GB download, 6.6 GB on disk). To try another model, change `LLM_MODEL` in `config.py`. Run with `--no-llm` to switch it off.

**Safe by design:** the LLM runs in a background thread, so the camera never waits. Until its sentences are ready (or if Ollama isn't running, or the model isn't downloaded) the raw words are shown, exactly as before. The raw words of the chosen language are always shown under the sentence on the page ("Signed: …"), so nothing the LLM changed is hidden. Each language is checked on its own: an answer much longer than the input (more than `2 × words + LLM_EXTRA_WORDS`) is rejected as made up, and a "Malayalam" answer without Malayalam script is rejected; a rejected language keeps its raw words.

Measured with Gemma 4 E4B on this laptop (2026-12-21): about 0.4 s per sentence once loaded; about 19 s to load the model the first time (done at start-up).

| Function / class | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `ENGLISH`, `MALAYALAM` | Names of the two input languages. | constants | — | everywhere |
| `PROMPTS` | The instructions for English words / for Malayalam spelled words. | dict of str | — | `OllamaClient.generate` |
| `REPLY_FORMAT` | JSON schema `{"en": str, "ml": str}` that Ollama makes the model follow. | dict | — | `OllamaClient.generate` |
| `build_prompt(words, language)` | The message for one request: `"WATER WHERE ->"` (English in upper case). | list of str, language | str | `OllamaClient.generate`, tests |
| `_clean_text(text, words)` | One field made safe: first line, no quotes or "Sentence:" prefix; `None` if empty or too long. | str, list | str or `None` | `parse_reply` |
| `parse_reply(text, words)` | Reads the JSON answer and cleans both fields; `ml` must contain Malayalam script. | str, list of str | `{"en", "ml"}` (a field may be `None`) or `None` | `SentenceRefiner._ask`, tests |
| `class OllamaClient(model, url, timeout)` | Talks to Ollama over plain HTTP (Python's `urllib`, no extra package). | model name, URL, seconds | object | `SentenceRefiner` |
| `OllamaClient.check()` | Is Ollama running and the model downloaded? | none | `(ok, message)` | `SentenceRefiner.start`, tests |
| `OllamaClient.warm_up()` | Loads the model into memory so the first sentence is not slow. | none | none | `SentenceRefiner._run` |
| `OllamaClient.generate(words, language)` | Asks for the two sentences (`/api/chat`, JSON format, no "thinking", low temperature). | list of str, language | raw answer str; raises `OSError`/`ValueError` | `SentenceRefiner._ask` |
| `class SentenceRefiner(client, enabled)` | Runs the LLM in a background thread and remembers the answers (per language and words). | client (default `OllamaClient()`), bool | object | `web_server.main`, `app.run`, tests |
| `SentenceRefiner.start()` | Checks Ollama and starts the thread. | none | status message | `web_server.main`, `app.run` |
| `SentenceRefiner.request(words, language)` | Asks for these words without waiting; if busy, only the newest words are sent next. | list of str, language (default English) | none | `Engine.lines`, `app.run` |
| `SentenceRefiner.result(words, language)` | The sentences for exactly these words. | list of str, language | `{"en", "ml"}` or `None` (not ready / off) | `Engine.lines`, `app.run` |
| `SentenceRefiner.refine_now(words, language)` | Same, but waits for the answer. | list of str, language | `{"en", "ml"}` or `None` | `Engine.finish_session`, tests |
| `SentenceRefiner.status()` | For the page: model, state (`off`, `unavailable`, `busy`, `ready`), message. | none | dict | `Engine.snapshot` |
| `SentenceRefiner._key` / `_ask` / `_run` | (language, words) → cache key / one request / the background thread (warm-up, then the newest request). | — | — | inside the class |

---

## `web_server.py` (the SignBridge website)
The main web version. The same pipeline as `app.py` runs here in Python; the page in [`web/`](../web/README.md) only **displays** the result. It reuses `PredictionSmoother`, `SentenceBuffer` and `FpsCounter` from `app.py` and `load_model` from `web_app.py`. Only Python's built-in `http.server` is used (no extra packages), and it listens on `127.0.0.1` only, so other computers can't see the webcam.

How the page and Python talk:
* `GET /` and other paths: the files in `web/` (plus the Malayalam font from `assets/fonts/`). Paths outside `web/` are refused.
* `GET /frame.jpg?after=<id>`: the **newest** webcam frame (JPEG, with hand skeletons) that is newer than frame `<id>`; it waits up to 1 s for one, else answers 204. The page asks again as soon as it has drawn a frame, so old frames are skipped and the video never lags behind (an endless MJPEG stream lagged, because frames piled up in network buffers when the browser fell behind). Connections are kept open (HTTP/1.1), so frames don't each need a new connection.
* `GET /api/state`: everything the page shows (sentence in both languages, gesture status, history, FPS, demo flag) as JSON. The page asks 4 times a second.
* `GET /api/signs`: the vocabulary for the About page.
* `GET /api/recordings`: the saved session recordings (newest first). `GET /recordings/<id>.webm|.mp4|.jpg`: their files, with `Range` support so the player can seek. Only file names that match the recording-id pattern are served.
* `POST /api/session/stop`: the page uploads the session's video (raw bytes, `Content-Type: video/webm` or `video/mp4`, header `X-Session-Id`). It is streamed to `recordings/<id>.part` in 1 MB pieces, never held in memory, then saved with the translations. Wrong id, empty or non-video uploads, uploads over `MAX_RECORDING_MB`, a full disk, or a POST from another website are refused, and the connection is closed so unread bytes can't be mistaken for a new request.
* `POST /api/<action>`: the buttons: `camera/start`, `camera/stop`, `translate/start`, `translate/stop`, `clear`, `history/clear`, `reset`, `simulate` (demo mode only), `speak`, `mode` (JSON body `{"mode": "spell"}` or `"words"`), `spell/space`, `spell/backspace`, `spell/repeat`, `session/start` (a recording started), `recordings/delete` (JSON body `{"id": "..."}`), and for the Record page `record/start` (JSON body `{"sign": "hello", "count": 30}`; it also starts the camera), `record/stop`, `record/undo`. Bad input (unknown sign, bad count, broken JSON) gets a 400 with an `error` message. A POST whose `Origin` header is another website is refused, so other web pages can't press the buttons.

**Speed fixes (measured on this laptop):** (1) `full_speed_on_windows()` switches off Windows 11 power throttling (EcoQoS). Otherwise, while you look at the browser, Windows treats the server as background work and moves it to the CPU's slow cores: MediaPipe went from 12 ms to 88–160 ms per frame (≈300 ms with hands), so video and skeleton lagged at ~3 FPS. (2) `LatestFrameReader` reads the camera nonstop and keeps only the newest frame, so when a frame takes longer than 33 ms the camera driver can't queue up old pictures. The live loop runs in its own thread inside `Engine`, with the same steps as `app.py`: take the newest frame, mirror, landmarks, draw the skeleton **on that same frame**, model, publish. (A version that ran tracking in a second thread and drew the newest available skeleton on later frames made the skeleton trail moving hands, so it was dropped.) The page shows the honest frame rate from `RateMeter`; a lock stops a web request and the loop from changing the state at the same moment. **Record page** (training data from the website): the same rules and files as `collect_data.py`: a countdown (`COUNTDOWN_FIRST`, then `COUNTDOWN_BETWEEN` seconds), `SEQ_LEN` recorded frames, saved as `data/<sign>/<n>.npy` (30 × 126, float32) numbered after the highest existing file so nothing is overwritten (`next_sample_index` from `collect_data.py`). A real sign with hands in under `MIN_HAND_COVERAGE` of the frames is not saved and is recorded again; the `nothing` class may have no hands. Countdown frames are never saved, and translation pauses while recording. It records in the same live loop as the translator, so samples look exactly like what recognition sees later. **Undo** deletes only files saved from the page in this session.

**Two modes.** **Words** is the LSTM (30 frames → one sign from `signs.json`). **Spell** uses the fingerspelling model from `train_letters.py` (`models/isl_letters.keras`): every frame with a hand goes through that model (about 1 ms), and a `Speller` (`speller.py`) turns the letters into words that are shown as a subtitle at the bottom of the video. Spelled words that exist in `signs.json` (e.g. WATER) get their Malayalam text; other words stay in English in the Malayalam line. Spell is the default when only the letters model exists. With both letter models trained, `Engine.set_letters_language` (`POST /api/letters {"language": "english"|"malayalam"}`) switches Spell mode between them: a word still being spelled is finished first. With Malayalam letters the Malayalam line is the spelled script and the English line its Latin spelling; once the LLM answers, both lines show its sentences (it gets the spelled script as Malayalam). The Record page also lists the Malayalam letters (`letter_ml:<label>`, saved in `data_letters_own_ml/`). "Demo mode" means there is no model for the **current** mode.

Without a trained model the page runs in clearly labelled **demo mode**: the camera and skeletons work, and **Simulate a sign** adds sample words marked "demo". Don't run it while `app.py` or `web_app.py` is using the webcam.

**Run:** `.venv\Scripts\python src\web_server.py` (options: `--camera`, `--port`, `--threshold`, `--stable`, `--models-dir`, `--data-dir`, `--recordings-dir`, `--no-browser`)

**Named translations.** **Start Camera** or **Start Translation** asks for a **name**. `start_session(name)` then begins a new session: the sentence and the spelled text are cleared (a new translation never continues the previous one), and translation switches on (it is off until then). **Stop Translation** (`set_translating(False)`) or **Stop Camera** ends it (`_end_session`), and it is saved under that name. **Session recording.** While a session runs, the page records it. The **browser** records the video it shows (with the hand skeletons), and the timer runs on the page. The engine keeps a `session` dict: every translation made meanwhile goes into it with its time in seconds (`_remember`), and a thumbnail (the frame after `THUMBNAIL_AFTER_SECONDS`) is kept. `stop_camera` finishes a word being spelled and marks the session as ended. The page then uploads the video, and `finish_session` saves everything with `recordings.save_session`.

| Function / class | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `gesture_status(camera_on, translating, demo, current, confidence, window_fill, hands, threshold)` | Text and colour level of the "Gesture status" pill. | bools, label or None, float, ints | `(text, level)`; level is `off` / `idle` / `busy` / `good` | `Engine.snapshot`, tests |
| `letter_debug(features, probabilities, labels, top)` | Spell-mode debug line: the 3 most likely letters and which hand slots (1 = Left, 2 = Right) are filled, to see live why a letter isn't recognised. | (126,) vector, array or None, list, int | `{"top": [{"letter", "p"}], "slots": [bool, bool]}` | `Engine.spell_frame`, tests |
| `spell_status(camera_on, translating, has_model, hands, spell, threshold)` | The same pill in Spell mode ("Show a letter", "Holding: A (97%)", "Added: A"). | bools, int, `Speller.view()` dict, float | `(text, level)` | `Engine.snapshot`, tests |
| `full_speed_on_windows()` | Turns off Windows power throttling for this process and sets "above normal" priority (no effect on other systems). | none | bool (accepted?) | `main`, tests |
| `count_samples(data_dir, labels)` | Counts each sign's own (`<n>.npy`) and imported (`include_<n>.npy`) samples. | path, labels | dict label → `{own, imported}` | `Engine`, tests |
| `class LatestFrameReader` | Reads the webcam in its own thread and keeps only the newest frame (`frame_id`, `captured_at`, `ok`). | opened `cv2.VideoCapture` | object | `_camera_loop`, tests |
| `LatestFrameReader.latest(after, timeout)` | The newest frame if newer than `after`. | frame id, seconds | `(frame_id, frame, captured_at)` or None | `_camera_loop`, tests |
| `LatestFrameReader.stop()` | Stops the reading thread (before `cap.release()`). | none | none | `_camera_loop`, tests |
| `class RateMeter` / `tick(now)` | Frames per second counted over whole seconds (averaging 1/gap per frame hid stutters: it showed 34 FPS while the real rate was 5). | optional time | float rate | `_camera_loop`, tests |
| `class Engine` | Owns the webcam thread, the models, the sentence, the speller and the history. | model or None, labels, `Translator`, `Speaker`, camera index, threshold, stable, `data_dir`, `letters_model`, `letter_labels`, `mode`, `letters_dir` (own letter recordings), `recordings_dir`, `refiner` (`llm.SentenceRefiner`, None = LLM off) | object | `main`, tests |
| `Engine._is_demo()` | True when the current mode has no model. | none | bool | `__init__`, `set_mode` |
| `Engine.raw_lines()` | The recognised words before the LLM: `(english, malayalam, finished_words)`, at most `MAX_SENTENCE_WORDS` words (a word still being spelled is not finished; with Malayalam letters the finished words are in Malayalam script). | none | tuple | `lines`, `snapshot` |
| `Engine.llm_language()` | Which language the LLM gets: `MALAYALAM` while spelling with Malayalam letters, else `ENGLISH`. | none | str | `lines`, `add_word` |
| `Engine.lines()` | The text to show, copy and speak: `(english, malayalam)`. Both = the LLM's sentences once ready (asked for here, answered in the background), else the raw words; a language the LLM failed keeps its raw words; a word still being spelled is added raw. | none | tuple of str | `snapshot`, `speak` |
| `Engine.set_mode(mode)` | Switches between `"words"` and `"spell"`; raises `ValueError` for anything else (so does an unknown `mode` given to `Engine`). | str | none | `/api/mode`, tests |
| `Engine.spell_frame(features, hands, now)` | Spell mode, one frame (lock held): letters model → `letter_debug` (kept in `spell_debug`) → `Speller.update`; a finished word goes to the history. | (126,) vector, int, time | none | `_camera_loop`, tests |
| `Engine.add_word(word, confidence)` | Puts a spelled word in the history (lock held); confidence = the word's least sure letter; `lang` = `llm_language()`. | str, float | none | `spell_frame`, `spell_space` |
| `Engine.spell_space()` / `spell_backspace()` / `spell_repeat()` | End the word now / delete the last letter / add the last letter again. | none | none | `/api/spell/space`, `/api/spell/backspace`, `/api/spell/repeat`, tests |
| `Engine.camera_on()` | Is the webcam thread running? | none | bool | `snapshot`, `send_frame` |
| `Engine.snapshot()` | Everything the page shows (incl. `fps`, `delay_ms` camera→ready, `process_ms` MediaPipe time, `signed` / `signed_ml` = the raw words in English / Malayalam, `llm` = the LLM status `spell_debug` = `letter_debug()` of the last frame and `letter_samples` = recorded samples per letter for the Record page), as a JSON-ready dict. | none | dict | `/api/state`, tests |
| `Engine.signs()` | The vocabulary without the idle class. | none | list of `{label, en, ml}` | `/api/signs`, tests |
| `Engine.add_sign(label, confidence)` | Adds a sign to the sentence and the history (`confidence=None` means demo data). Call with the lock held. | str, float or None | none | `_camera_loop`, `simulate`, tests |
| `Engine.simulate()` | Demo mode in Words mode only: adds the next sign from `signs.json`. | none | none | `/api/simulate` |
| `Engine.clear()` / `clear_history()` / `reset()` | Empty the sentence / the history / both. | none | none | buttons, tests |
| `Engine._count_samples()` | Recounts saved samples of every sign (`sample_counts`) and letter (`letter_counts`). | none | none | `__init__`, `record_frame`, `undo_last_sample` |
| `Engine._record_target(sign)` | Folder and display names for a Record-page choice: a sign → `data/<sign>/`, `"letter:C"` → `data_letters_own/C/` ("Letter C"). | str | `(Path, en, ml)` or None | `start_recording`, `record_frame`, `_recording_view`, `undo_last_sample` |
| `Engine.start_recording(sign, count)` | Starts a recording of `count` samples (1–200) of a sign or a letter (`"letter:C"`); raises `ValueError` for bad input. | str, int | none | `/api/record/start`, tests |
| `Engine.record_frame(features, now)` | One step of the recording per frame (lock held): countdown → `SEQ_LEN` frames → hand check → save → next countdown; ends at the target. | (126,) vector, time | none | `_camera_loop`, tests |
| `Engine.stop_recording()` | Stops; saved files are kept. | none | none | `/api/record/stop`, tests |
| `Engine.undo_last_sample()` | Deletes the newest file saved from the page this session. | none | bool (deleted?) | `/api/record/undo`, tests |
| `Engine._recording_view()` | The recording in progress as JSON for the page (phase, seconds left, frames, done/target). | none | dict or None | `snapshot` |
| `Engine.set_translating(on)` | Switches recognition on or off; the camera keeps running. Off = Stop Translation, which also ends the session. | bool | none | buttons |
| `Engine.speak()` | Speaks the sentence with the offline Windows voice. | none | bool (started?) | `/api/speak` |
| `Engine.start_camera()` / `stop_camera()` | Starts the webcam thread / stops it and frees the webcam. | none | none | buttons, `main` |
| `Engine._camera_loop()` | The live loop: newest frame (via `LatestFrameReader`), mirror, (while recording: `record_frame` instead of translating; in Spell mode: `spell_frame` instead of the LSTM, with `Speller.interrupt()` whenever spelling resumes after a break), landmarks, draw the skeleton on the same frame, LSTM every `PREDICT_EVERY` frames, smoothing, publish the JPEG. | none | none | thread from `start_camera` |
| `Engine.wait_for_frame(after, timeout)` | Waits for a frame newer than `after` and returns the newest one. | frame id, seconds | `(frame_id, jpeg_bytes)` or None | `send_frame`, tests |
| `Engine._remember(entry)` | Adds a translation to the history and, while recording, to the session with its time `t` and `lang` (the language of the signed word, default English) (lock held). | dict | none | `add_sign`, `add_word` |
| `Engine.start_session(name)` | Starts a new, named session: checks the name, clears the text, switches translation on (an unfinished earlier session is dropped); `ValueError` for a bad name. | str | session id | `/api/session/start` (JSON `{"name": ...}`), tests |
| `Engine._end_session()` | Ends the session in progress (lock held): finishes a word being spelled, marks it ended, keeps a thumbnail. | none | none | `set_translating(False)`, `stop_camera` |
| `Engine.session_id()` | Id of the session in progress, or None. | none | str or None | upload handler |
| `Engine.finish_session(session_id, video_path, extension)` | Saves the session with its uploaded video, plus the whole translation as one LLM sentence in both languages (`refine_now`; Malayalam script if every word was spelled with Malayalam letters (`lang` of the items), else English; raw words if the LLM is off); `ValueError` if that session isn't the one in progress. | str, Path, str | metadata dict | upload handler |
| `Engine.discard_session()` | Drops the session without saving (bad or empty upload). | none | none | upload handler |
| `Engine.list_recordings()` / `delete_recording(id)` | The saved sessions / delete one (`ValueError` for a bad id). | — / str | list / bool | `/api/recordings`, `/api/recordings/delete` |
| `static_path(url_path, web_dir)` | Maps a URL to a file in `web/`, refusing anything outside it. | str, path | Path or None | `do_GET`, tests |
| `make_handler(engine, web_dir)` | Builds the request handler class (`do_GET`, `do_POST`, `send_frame`, `send_body`, `send_json`, and for recordings `receive_recording` (the upload), `send_file` (with Range), `refuse` and `other_site`). | `Engine`, path | handler class | `make_server` |
| `make_server(engine, host, port, web_dir)` | Creates the threaded web server (port 0 = any free port). | `Engine`, str, int, path | `ThreadingHTTPServer` | `main`, tests |
| `parse_args(argv)` | Command-line options. | list or None | `argparse.Namespace` | `main` |
| `main(argv)` | Loads the LSTM and (if present) the letters model, starts the LLM (`--no-llm` = off), starts the server, opens the browser; Ctrl+C stops it and frees the webcam. | list or None | none | `__main__` |

---

## `speller.py` (Spell mode: letters → words)
The rules, which are easy to show live: **hold** a letter steady for `LETTER_HOLD_SECONDS` (0.8 s) and it is added. A held letter is added **once**; to add the same letter again (the "LL" in HELLO), **release** it and sign it again. Release = relax the hand in view (no letter above the threshold) for `RELAX_SECONDS` (0.4 s), or lower it out of view for `RELEASE_SECONDS` (0.25 s), or sign a different letter in between. The **Repeat letter** button also doubles the last letter. Shorter gaps (MediaPipe losing the hand for a frame or two, or the confidence dipping for a moment) and one-frame flickers to another letter are ignored, so a held letter is never doubled. Space and Backspace don't make a still-held letter come straight back either. Keep your hands out of view for `WORD_GAP_SECONDS` (1 s) to **end the word**. Letters under `SPELL_THRESHOLD` (90%) are ignored. The time is passed in, so the tests don't have to wait.

| Function / class | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `class Speller(labels, threshold, hold_seconds, word_gap_seconds, release_seconds, relax_seconds)` | Keeps `words` (finished) and `current` (being spelled) and decides when a letter counts. Also keeps each letter's confidence: a word's confidence (`last_word_confidence`) is its least sure letter. | label list, float, seconds, seconds, seconds, seconds | object | `web_server.Engine`, tests |
| `Speller.reset()` / `_reset_hold()` | Forget everything / forget only the letter being held. | none | none | `__init__`, `Engine.clear` |
| `Speller.update(probabilities, now)` | One frame: `None` = no hand (may end the word), else the model output (may add a letter). | (num_letters,) array or None, seconds | finished word or None | `Engine.spell_frame`, tests |
| `Speller._no_hand(now)` | The no-hand part of `update`: gaps under `RELEASE_SECONDS` are ignored; then the letter is released; after `WORD_GAP_SECONDS` the word ends. | seconds | finished word or None | `update` |
| `Speller._relaxed(now)` | The hand-in-view-but-unsure part of `update`: after `RELAX_SECONDS` without a confident letter, the letter is released (can be repeated). | seconds | none | `update` |
| `Speller.repeat_letter()` | Adds the last letter of the current word again ("Repeat letter" button); no-op on an empty word. | none | none | `Engine.spell_repeat`, tests |
| `Speller.interrupt()` | Forgets the timers after a pause (translation off, recording, mode switch, camera restart), so an old timer can't add a letter or end the word. Keeps the text. | none | none | `Engine._camera_loop`, tests |
| `Speller.finish_word()` | Ends the current word (like Space). | none | word or None | `_no_hand`, `Engine.spell_space`, tests |
| `Speller.backspace()` | Deletes the last letter; on an empty word, reopens the previous word. A still-held letter is not re-added. | none | none | `Engine.spell_backspace`, tests |
| `Speller.text()` | Finished words plus the current word. | none | str | tests |
| `Speller.view(max_words)` | Data for the spell bar: words (only the latest, so the subtitle never covers the video), current, letter, confidence, progress (0–1), holding. | int or None | dict | `Engine.snapshot`, tests |
| `malayalam_for(word, mapping)` | Malayalam for a spelled word if `signs.json` has it, else the word itself. | str, dict | str | `Engine`, tests |
| `load_letters_model(models_dir, language)` | Loads `isl_letters.keras` + `letters_labels.json`, or for `"malayalam"` `isl_letters_ml.keras` + `letters_ml_labels.json`. | path, str | `(model, labels)` or `(None, [])` | `web_server.main` |
| `EnglishWriter` | Writer for letters A–Z / 1–9: a word is its labels joined. | | | `Speller` |
| `MalayalamWriter(letters)` | Writer for Malayalam letters: `script(labels)` gives Malayalam script (a vowel after a consonant becomes its vowel sign, `MALAYALAM_VOWEL_SIGNS`), `roman(labels)` the Latin spelling, `symbol(label)` one letter; `space_label = "Space"` ends the word. | dict label → text | | `Speller`, `Engine` |
| `load_malayalam_letters(path)` / `make_writer(language)` | Read `malayalam_letters.json` / make the writer for `"english"` or `"malayalam"`. | | | `Engine`, tests |

---

## `recordings.py` (saved translator sessions)
Each session is stored as `recordings/<id>.webm` (or `.mp4`), `<id>.jpg` (the thumbnail) and `<id>.json` (its name, start time, length, mode, the translations with their times, and the full English and Malayalam text). The id is the start time (`20261215-163012`), so names sort by date. **Safety:** only names matching the id pattern are ever read, served or deleted, so a request can never reach another file. The JSON is written last (and atomically), so a half-saved session never shows up in the list, and a broken file is skipped instead of breaking the page.

| Function | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `clean_name(name)` | Checks and tidies a translation's name: removes control characters, collapses spaces, 1–60 characters, any language. `ValueError` otherwise. | str | str | `Engine.start_session`, tests |
| `valid_id(session_id)` | Does the id match the pattern (`20261215-163012` or `...-2`)? | str | bool | `list_sessions`, `delete_session`, tests |
| `new_id(folder, now)` | A new, unused id from the time (adds `-2`, `-3`, ... if needed). | Path, datetime | str | `Engine.start_session`, tests |
| `video_extension(content_type)` | `video/webm` → `webm`, `video/mp4` → `mp4`; `ValueError` for anything else. | str | str | upload handler, tests |
| `joined_text(items, key)` | All `en` (or `ml`) texts of the items, space-separated. | list, str | str | `save_session` |
| `save_session(folder, session, video_path, extension)` | Moves the uploaded video into place, writes the thumbnail and the JSON (`english` / `malayalam` = the LLM's sentences in `session["sentence"]` if there are some, `signed` / `signed_ml` = the raw words). | Path, dict, Path, str | metadata dict | `Engine.finish_session`, tests |
| `list_sessions(folder)` | Every complete session, newest first; broken or incomplete ones are skipped. | Path | list of dicts | `Engine.list_recordings`, tests |
| `delete_session(folder, session_id)` | Deletes the JSON first, then the video and the picture. | Path, str | bool | `Engine.delete_recording`, tests |
| `recording_file(folder, name)` | The file for `/recordings/<name>`, only for recording file names. | Path, str | Path or None | `do_GET`, tests |
| `parse_range(header, size)` | Reads `Range: bytes=...` for seeking. | str or None, int | `(start, end)`, None (whole file) or `"invalid"` | `send_file`, tests |
| `free_space_ok(folder, needed_bytes)` | Is there room for the upload plus 100 MB? | Path, int | bool | upload handler |

---

## `speech.py` (optional text-to-speech)
It speaks the sentence with the speech engine built into Windows (System.Speech, the same voices as Narrator), called through PowerShell. It works offline and needs no extra packages. The text is passed through stdin as UTF-8, so quotes or Malayalam letters can't break the command. Speaking runs in a separate process, so the video never freezes. Windows normally only has English voices, so only English is spoken. If a Malayalam (`ml-IN`) voice is installed, Malayalam is spoken afterwards automatically. On other operating systems speech is simply turned off.

| Function / class | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `build_command(culture)` | The PowerShell command that speaks stdin text with a voice of that language. | str, e.g. `"en-US"` | list of str | `_start_chain`, tests |
| `installed_cultures()` | Languages of the installed Windows voices. | none | set of str | `Speaker.__init__` |
| `class Speaker` | Detects voices; `enabled` / `malayalam` say what is possible. | none | object | `app.run`, `web_app.main`, `__main__`, tests |
| `Speaker.say(english, malayalam)` | Starts speaking without blocking; ignored while already speaking. | str, str | bool (started or not) | `app.run` (key `t`), `web_app.main` (Speak), tests |
| `Speaker.is_busy()` | True while still speaking. | none | bool | `say`, tests |
| `Speaker.stop()` | Stops speaking (when the app quits). | none | none | `app.run` |
| `_start_chain(jobs)` | Runs the languages one after another in a background process. | list of (culture, text) | `subprocess.Popen` | `Speaker.say` |

**Run (sound check):** `.venv\Scripts\python src\speech.py`
