# tests/ — automatic checks

## Purpose
Unit tests for every part of the project that doesn't need a webcam. They cover the Landmarks maths, data loading and augmentation, the model's shape, the Mapping, the Display text and the live app's smoothing logic. If a code change breaks something, these catch it immediately. We use **pytest**: every function whose name starts with `test_` is run, and it fails if an `assert` is false.

## How to run
From the `isl-translator/` folder:
```
.venv\Scripts\python -m pytest -v
```
(74 tests, about 20 seconds. `test_train.py` is the slowest because it loads TensorFlow.)

## Contents
| File | One-line description |
|---|---|
| `conftest.py` | pytest set-up: adds the project folder to Python's path so `import config` works. |
| `test_landmarks.py` | Feature vector and normalisation maths in `src/landmarks.py`. |
| `test_collect_data.py` | Sample numbering and command-line options in `src/collect_data.py`. |
| `test_extract_from_videos.py` | Name cleaning, trimming and resampling in `src/extract_from_videos.py`. |
| `test_preprocess.py` | Loading, the stratified split and augmentation in `src/preprocess.py`. |
| `test_train.py` | Model input/output shape and per-source accuracy in `src/train.py`. |
| `test_translator.py` | Sign lookups and error messages in `src/translator.py`. |
| `test_render.py` | The font loads, text is drawn, and Malayalam conjuncts are shaped. |
| `test_app.py` | Prediction smoothing, the sentence buffer and the FPS counter in `src/app.py`. |
| `test_speech.py` | The speech command and the disabled/empty cases in `src/speech.py`, without making any sound. |

## `test_speech.py`
| Function | What it checks | Tests |
|---|---|---|
| `test_build_command_selects_language` | The voice language is in the command, and the text comes from stdin rather than being pasted into it. | `build_command` |
| `test_disabled_speaker_does_nothing` | With no voices, `say` returns False. | `Speaker.say` |
| `test_empty_sentence_is_not_spoken` | An empty sentence isn't spoken. | `Speaker.say` |

## `test_landmarks.py`
| Function | What it checks | Tests |
|---|---|---|
| `_fake_hand(seed)` | Helper: makes a random (21, 3) hand. Input: int seed. Output: (21, 3) float32 array. | used below |
| `test_feature_vector_has_fixed_length` | The vector is always 126 long, whichever hands are present. | `build_feature_vector` |
| `test_default_feature_count_is_126` | 2 × 21 × 3 = 126. | `config.NUM_FEATURES` |
| `test_missing_hand_is_zeros` | A missing right hand becomes 63 zeros. | `build_feature_vector` |
| `test_no_hands_is_all_zeros` | No hands gives an all-zero vector. | `build_feature_vector` |
| `test_wrist_becomes_origin` | After normalising, the wrist is (0, 0, 0). | `normalise_hand` |
| `test_hand_size_becomes_one` | After normalising, the wrist-to-knuckle distance is 1. | `normalise_hand` |
| `test_position_invariance` | Moving the hand doesn't change the features. | `normalise_hand` |
| `test_scale_invariance` | A bigger (closer) hand gives the same features. | `normalise_hand` |
| `test_zero_hand_does_not_divide_by_zero` | All-zero input gives zeros, not NaN. | `normalise_hand` |
| `test_hand_coverage` | 3 of 4 frames with hands gives 0.75; empty input gives 0. | `hand_coverage` |
| `test_hands_detected_count` | It counts 0, 1 or 2 hands correctly. | `LandmarkExtractor.hands_detected` |

## `test_collect_data.py`
| Function | What it checks | Tests |
|---|---|---|
| `test_next_index_empty_or_missing_folder` | It starts at 0. | `next_sample_index` |
| `test_next_index_continues_numbering` | 0, 1, 5 existing gives 6, so nothing is overwritten. | `next_sample_index` |
| `test_next_index_ignores_include_files` | `include_9.npy` doesn't affect our numbering. | `next_sample_index` |
| `test_parse_args_defaults` | With no options, it uses the defaults from `config.py`. | `parse_args` |
| `test_parse_args_custom` | `--signs` and `--sequences` are read correctly. | `parse_args` |

## `test_extract_from_videos.py`
| Function | What it checks | Tests |
|---|---|---|
| `seq_with_left_hand(values)` | Helper: a sequence whose left-hand numbers in frame t equal `values[t]`. Input: list of floats. Output: (T, 126) array. | used below |
| `test_normalise_name` | `"12. Thank you"` → `thank_you`, and similar cases. | `normalise_name` |
| `test_parse_mapping` | `"Thank You=thank_you"` parsing and the bad-input error. | `parse_mapping` |
| `test_find_word_folders` | Videos are found and merged across categories; non-video files are ignored. Uses pytest's `tmp_path` folder. | `find_word_folders` |
| `test_resample_to_exact_length` | Any length becomes 30 frames. | `resample_sequence` |
| `test_resample_same_length_is_unchanged` | 30 frames in gives the same 30 frames out. | `resample_sequence` |
| `test_resample_interpolates_between_present_hands` | Frames 1 and 3 give 1, 2, 3. | `resample_sequence` |
| `test_resample_never_blends_with_missing_hand` | No fake half-hands are created. | `resample_sequence` |
| `test_trim_idle_removes_empty_start_and_end` | Idle start and end are cut; a gap in the middle is kept. | `trim_idle` |
| `test_trim_idle_all_empty_unchanged` | A video with no hands is left alone. | `trim_idle` |
| `test_next_include_index` | Next `include_<n>` number; own recordings are ignored. | `next_include_index` |

## `test_preprocess.py`
| Function | What it checks | Tests |
|---|---|---|
| `make_sample(rng, right_hand)` | Helper: a random (30, 126) sample, optionally with the right hand missing. | used below |
| `data_dir` (fixture) | Builds a fake `data/` folder: 3 signs × 20 samples, 2 of them INCLUDE. | used below |
| `test_source_of` | Detects own vs INCLUDE files by file name. | `source_of` |
| `test_discover_labels_sorted_and_non_empty_only` | Empty folders are ignored and labels come back sorted. | `discover_labels` |
| `test_load_dataset_shapes` | X is (60, 30, 126), with 20 samples per class. | `load_dataset` |
| `test_load_dataset_rejects_wrong_shape` | A badly shaped file gives a clear error. | `load_dataset` |
| `test_load_dataset_empty_folder` | No data gives a clear error. | `load_dataset` |
| `test_split_is_stratified_and_disjoint` | 70/15/15 sizes, every sign in every part, no sample used twice. | `split_dataset` |
| `test_split_is_repeatable` | The same seed gives the same split. | `split_dataset` |
| `test_split_needs_enough_samples` | Fewer than 7 samples per sign gives an error. | `split_dataset` |
| `test_load_files_matches_labels` | Class ids come from the folder names. | `load_files` |
| `test_augment_keeps_shape_and_changes_values` | Same shape, different numbers. | `augment_sequence` |
| `test_augment_keeps_missing_hand_zero` | A missing hand stays zeros. | `augment_sequence` |
| `test_augment_dataset_size_and_labels` | 10 samples × (1 + 2 copies) = 30, with balanced labels. | `augment_dataset` |
| `test_augment_dataset_zero_copies_keeps_originals` | `copies=0` means no augmentation. | `augment_dataset` |

## `test_train.py`
| Function | What it checks | Tests |
|---|---|---|
| `test_model_input_and_output_shape` | Input (None, 30, 126) → output (None, num_signs). | `build_model` |
| `test_model_outputs_probabilities` | Each output row adds up to 1 (softmax). | `build_model` |
| `test_accuracy_by_source_splits_own_and_include` | Separate accuracy for own and INCLUDE samples. | `accuracy_by_source` |
| `test_accuracy_by_source_without_include` | With no INCLUDE samples, that entry is left out. | `accuracy_by_source` |

## `test_translator.py`
| Function | What it checks | Tests |
|---|---|---|
| `test_known_sign_returns_both_languages` | `thank_you` gives `("Thank you", "നന്ദി")`. | `Translator.translate` |
| `test_unknown_sign_raises_clear_error` | An unknown label raises `MissingSignError`. | `Translator.translate` |
| `test_every_configured_sign_has_a_translation` | Every sign in `config.SIGNS` is in `signs.json`. | `Translator.check_labels` |
| `test_check_labels_lists_missing` | The error message names the missing label. | `Translator.check_labels` |
| `test_entry_without_malayalam_is_rejected` | A JSON entry without `ml` is rejected. | `Translator.__init__` |
| `test_real_signs_have_non_empty_text` | Every sign except `nothing` has visible text. | `Translator.translate` |

## `test_render.py`
| Function | What it checks | Tests |
|---|---|---|
| `test_font_file_exists` | The Malayalam font is in `assets/fonts/`. | `config.MALAYALAM_FONT` |
| `test_draw_text_keeps_shape_and_changes_pixels` | Drawing keeps the image size and actually draws something. | `draw_text` |
| `test_empty_lines_are_skipped` | Empty strings draw nothing. | `draw_lines` |
| `test_malayalam_conjunct_is_shaped` | "ന്ദ" is drawn as one joined glyph, so it is narrower than three separate letters. It fails if raqm is missing. | `get_font`, Pillow shaping |

## `test_app.py`
| Function | What it checks | Tests |
|---|---|---|
| `probs(label, confidence)` | Helper: a fake model output where `label` wins. | used below |
| `feed(smoother, label, times, confidence)` | Helper: feeds the same output several times and returns the accepted labels. | used below |
| `make()` | Helper: a smoother with threshold 0.8 and 3 stable predictions. | used below |
| `test_sign_accepted_after_stable_predictions` | Accepted on the 3rd win in a row, not before. | `PredictionSmoother.update` |
| `test_low_confidence_is_ignored` | 50% confidence is never accepted. | `update` |
| `test_flicker_resets_streak` | A different sign in between restarts the count. | `update` |
| `test_low_confidence_frame_resets_streak` | One unsure prediction restarts the count. | `update` |
| `test_idle_class_is_never_emitted` | `nothing` never appears in the sentence. | `update` |
| `test_no_back_to_back_repeats` | Holding a sign gives only one word. | `update` |
| `test_repeat_allowed_after_idle` | Hands down, then the same sign again, gives the word again. | `update` |
| `test_different_sign_can_follow_directly` | Hello then water gives both. | `update` |
| `test_update_reports_current_label_and_confidence` | The on-screen label and confidence are returned. | `update` |
| `test_reset_forgets_last_word` | After `reset()` the same word can be accepted again. | `PredictionSmoother.reset` |
| `test_sentence_buffer_both_languages` | The English and Malayalam lines are built together. | `SentenceBuffer` |
| `test_sentence_buffer_shows_only_recent_words` | Only the last `max_words` words are shown. | `SentenceBuffer.lines` |
| `test_sentence_buffer_clear` | Clearing empties both lines. | `SentenceBuffer.clear` |
| `test_fps_counter_counts_frames` | It counts frames and gives a positive FPS. | `FpsCounter` |
