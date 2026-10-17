# tests/ — automatic checks

## Purpose
Unit tests for every part of the project that doesn't need a webcam. They check that the Landmarks, Mapping and Display stages behave correctly, so a code change that breaks something gets caught immediately. We use **pytest**: every function whose name starts with `test_` is run, and it fails if an `assert` is false.

## How to run
From the `isl-translator/` folder:
```
.venv\Scripts\python -m pytest -v
```

## Contents
| File | One-line description |
|---|---|
| `conftest.py` | pytest set-up: adds the project folder to Python's path so `import config` works. |
| `test_landmarks.py` | Checks the feature vector and normalisation maths in `src/landmarks.py`. |
| `test_translator.py` | Checks sign lookups and error messages in `src/translator.py`. |
| `test_render.py` | Checks the font loads, text is drawn, and Malayalam conjuncts are shaped. |

## `test_landmarks.py`
| Function | What it checks | Tests |
|---|---|---|
| `_fake_hand(seed)` | Helper: makes a random (21, 3) hand. Input: int seed. Output: (21, 3) float32 array. | used by the tests below |
| `test_feature_vector_has_fixed_length` | The vector is always 126 long, whichever hands are present. | `build_feature_vector` |
| `test_default_feature_count_is_126` | The config gives 2 × 21 × 3 = 126. | `config.NUM_FEATURES` |
| `test_missing_hand_is_zeros` | A missing right hand becomes 63 zeros. | `build_feature_vector` |
| `test_no_hands_is_all_zeros` | No hands gives an all-zero vector. | `build_feature_vector` |
| `test_wrist_becomes_origin` | After normalising, the wrist is (0, 0, 0). | `normalise_hand` |
| `test_hand_size_becomes_one` | After normalising, the wrist-to-knuckle distance is 1. | `normalise_hand` |
| `test_position_invariance` | Moving the hand doesn't change the features. | `normalise_hand` |
| `test_scale_invariance` | A bigger (closer) hand gives the same features. | `normalise_hand` |
| `test_zero_hand_does_not_divide_by_zero` | All-zero input gives zeros, not NaN. | `normalise_hand` |
| `test_hands_detected_count` | It counts 0, 1 or 2 hands correctly. | `LandmarkExtractor.hands_detected` |

## `test_translator.py`
| Function | What it checks | Tests |
|---|---|---|
| `test_known_sign_returns_both_languages` | `thank_you` gives `("Thank you", "നന്ദി")`. | `Translator.translate` |
| `test_unknown_sign_raises_clear_error` | An unknown label raises `MissingSignError`. | `Translator.translate` |
| `test_every_configured_sign_has_a_translation` | Every sign in `config.SIGNS` is in `signs.json`. | `Translator.check_labels` |
| `test_check_labels_lists_missing` | The error message names the missing label. | `Translator.check_labels` |
| `test_entry_without_malayalam_is_rejected` | A JSON entry without `ml` is rejected. Input: pytest's `tmp_path` folder. | `Translator.__init__` |
| `test_real_signs_have_non_empty_text` | Every sign except `nothing` has visible text. | `Translator.translate` |

## `test_render.py`
| Function | What it checks | Tests |
|---|---|---|
| `test_font_file_exists` | The Malayalam font is in `assets/fonts/`. | `config.MALAYALAM_FONT` |
| `test_draw_text_keeps_shape_and_changes_pixels` | Drawing text keeps the image size and actually draws something. | `draw_text` |
| `test_empty_lines_are_skipped` | Empty strings draw nothing. | `draw_lines` |
| `test_malayalam_conjunct_is_shaped` | "ന്ദ" is drawn as one joined glyph, so it is narrower than three separate letters. It fails if raqm is missing. | `get_font`, Pillow shaping |
