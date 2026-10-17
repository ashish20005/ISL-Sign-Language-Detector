# src/ — the program code

## Purpose
All the Python code for the translator lives here. Each file is one stage (or helper) of the pipeline:

```
Capture  ->  Landmarks  ->  Recognition  ->  Mapping  ->  Display
(OpenCV)    landmarks.py    (LSTM, Phase 3)  translator.py  render.py
```

## Contents
| File | One-line description |
|---|---|
| `__init__.py` | Empty file that makes `src` a Python package so tests can `import src.landmarks`. |
| `landmarks.py` | Turns one webcam frame into a 126-number feature vector using MediaPipe Hands. |
| `translator.py` | Looks up the English and Malayalam text for a sign label in `signs.json`. |
| `render.py` | Draws English and Malayalam text on OpenCV frames with Pillow, because OpenCV can't draw Malayalam. |

*Planned for later phases: `collect_data.py`, `preprocess.py`, `train.py`, `evaluate.py`, `app.py`, `extract_from_videos.py`.*

---

## `landmarks.py` (Landmarks stage)
MediaPipe finds up to two hands and gives 21 points per hand, each with x, y, z. We always output **126 numbers per frame**: the left hand's 63, then the right hand's 63. A hand that isn't visible is all zeros, so the length never changes.

**Normalisation** (why the model works anywhere in the frame): we move every point so the wrist is at (0, 0, 0), then divide by the distance from the wrist to the middle-finger knuckle. The same hand shape then gives the same numbers whether it is near or far, left or right in the frame.

**Mirroring rule:** frames must be flipped with `cv2.flip(frame, 1)` before `process()`. MediaPipe's left/right labels assume a mirror (selfie) view, so every part of the project must feed frames the same way.

| Function / class | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `normalise_hand(points)` | Moves the wrist to the origin and scales by hand size. | `points`: (21, 3) array | (21, 3) float32 array (zeros if hand size is 0) | `build_feature_vector`, tests |
| `normalise_pose(points)` | Same idea for body points: origin between shoulders, scaled by shoulder width. Only used if `config.USE_POSE` is on. | `points`: (33, 3) pose array | (7, 3) float32 array | `build_feature_vector` |
| `build_feature_vector(left_hand, right_hand, pose)` | Normalises each hand, fills missing hands with zeros, joins them into one vector. | each hand: (21, 3) array or `None`; `pose`: (33, 3) or `None` | (126,) float32 vector | `LandmarkExtractor.process`, tests |
| `_landmarks_to_array(landmark_list)` | Internal helper: MediaPipe landmark object → NumPy array. | MediaPipe landmark list | (N, 3) array | `LandmarkExtractor.process` |
| `class LandmarkExtractor` | Wraps MediaPipe so the rest of the code only sees NumPy vectors. Use it with `with LandmarkExtractor() as ex:`. | `static_image_mode`: bool (False for video) | object | `__main__` demo; later `collect_data.py`, `app.py`, `extract_from_videos.py` |
| `LandmarkExtractor.process(frame_bgr)` | Runs MediaPipe on one frame and builds the feature vector. | `frame_bgr`: mirrored BGR image (H, W, 3) | `(features, results)`: (126,) vector and a dict of raw MediaPipe results | demo, later recording and app |
| `LandmarkExtractor.draw(frame_bgr, results)` | Draws the hand skeletons onto the frame. | BGR image, `results` from `process` | nothing; edits the frame in place | demo, later recording and app |
| `LandmarkExtractor.hands_detected(features)` | Counts how many hands are in a feature vector (0, 1 or 2). | (126,) vector | int | demo, tests, later video import |
| `LandmarkExtractor.close()` | Frees MediaPipe resources. It is called automatically at the end of a `with` block. | none | none | `__exit__` |

**Run (webcam check):** `.venv\Scripts\python src\landmarks.py`, then press `q` to quit.

---

## `translator.py` (Mapping stage)
The model only outputs labels such as `thank_you`. This file turns a label into `("Thank you", "നന്ദി")` using `signs.json`.

| Function / class | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `class MissingSignError` | Error raised when a label has no entry in `signs.json`. | message | exception | `Translator` |
| `class Translator(json_path)` | Loads `signs.json` and checks every entry has both `en` and `ml`. | `json_path`: path (default `config.SIGNS_JSON`) | object; raises `ValueError` on a bad entry | tests, later `app.py` |
| `Translator.translate(label)` | Gives the two translations of one sign. | `label`: str | `(english, malayalam)` tuple of str; raises `MissingSignError` | tests, later `app.py` |
| `Translator.check_labels(labels)` | Checks at start-up that every trained label has a translation, so a mistake fails early. | list of str | nothing; raises `MissingSignError` listing all missing labels | tests, later `app.py` |

---

## `render.py` (Display helper)
`cv2.putText` only knows basic English letters, so Malayalam would show as `?????`. We convert the frame to a Pillow image, draw text with the **Noto Sans Malayalam** font, then convert it back.

Malayalam also needs **text shaping**: letters combine into conjuncts (ന + ് + ദ → ന്ദ) and vowel signs change position. Pillow only does this when its **raqm** engine is available (see `assets/README.md`).

| Function | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `_enable_fribidi()` | On Windows, makes the bundled `assets/fribidi/libfribidi-0.dll` findable so Pillow can switch on raqm. It runs once, before Pillow's font module is imported. | none | none | `render.py` itself, at import |
| `check_shaping()` | Reports whether Pillow can shape Malayalam properly. | none | bool | `_layout_engine`, `__main__` |
| `_layout_engine()` | Picks raqm if it is available, otherwise basic layout with a warning. | none | Pillow layout constant | `get_font` |
| `get_font(size, malayalam)` | Loads and caches a font: Malayalam, or a Latin system font for English. | `size`: int px; `malayalam`: bool | Pillow font | `draw_lines`, tests |
| `draw_text(frame_bgr, text, position, size, color, malayalam, background, padding)` | Draws one line of text. | BGR image; str; (x, y); int; (B, G, R); bool; (B, G, R) or None; int | new BGR image | tests, later `app.py`/`collect_data.py` |
| `draw_lines(frame_bgr, lines, background, padding)` | Draws many lines with only one image conversion, which keeps the app fast. | BGR image; list of `(text, (x, y), size, color, malayalam)` | new BGR image | `draw_text`, `__main__`, later `app.py` |
| `_bgr_to_rgb(color)` | Swaps the colour order from OpenCV's BGR to Pillow's RGB. | (B, G, R) | (R, G, B) | `draw_lines` |

**Run (visual check):** `.venv\Scripts\python src\render.py`. This writes `reports/render_test.png`; open it and check the Malayalam looks right.
