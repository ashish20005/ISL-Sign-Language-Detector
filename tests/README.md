# tests/ — automatic checks

## Purpose
Unit tests for every part of the project that doesn't need a webcam. They cover the Landmarks maths, data loading and augmentation, the model's shape, the Mapping, the Display text and the live app's smoothing logic. If a code change breaks something, these catch it immediately. We use **pytest**: every function whose name starts with `test_` is run, and it fails if an `assert` is false.

## How to run
From the `isl-translator/` folder:
```
.venv\Scripts\python -m pytest -v
```
(209 tests, about 20 seconds. `test_train.py` is the slowest because it loads TensorFlow.)

## Contents
| File | One-line description |
|---|---|
| `conftest.py` | pytest set-up: adds the project folder to Python's path so `import config` works. |
| `test_landmarks.py` | Feature vector and normalisation maths in `src/landmarks.py`. |
| `test_collect_data.py` | Sample numbering and command-line options in `src/collect_data.py`. |
| `test_extract_from_videos.py` | Name cleaning, trimming and resampling in `src/extract_from_videos.py`. |
| `test_preprocess.py` | Loading, the stratified split and augmentation in `src/preprocess.py`. |
| `test_train.py` | Model input/output shape and per-source accuracy in `src/train.py`. |
| `test_train_letters.py` | Image listing, mirroring, augmentation and model shape in `src/train_letters.py`. |
| `test_speller.py` | Holding letters, repeats, word gaps and editing in `src/speller.py`. |
| `test_recordings.py` | Ids, saving, listing, deleting, safe file names and Range parsing in `src/recordings.py`. |
| `test_translator.py` | Sign lookups and error messages in `src/translator.py`. |
| `test_llm.py` | The LLM sentence step in `src/llm.py` with a fake Ollama: prompts, JSON reply checking (English + Malayalam), background thread, fallbacks, and the website engine. |
| `test_render.py` | The font loads, text is drawn, and Malayalam conjuncts are shaped. |
| `test_app.py` | Prediction smoothing, the sentence buffer and the FPS counter in `src/app.py`. |
| `test_web_app.py` | The status line, subtitle HTML and demo fallback of the Streamlit page in `src/web_app.py`. |
| `test_web_server.py` | The SignBridge website server in `src/web_server.py`: status text, safe file paths, demo engine and the HTTP API, without a webcam. |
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
| `test_hand_detection_is_strict_enough_to_ignore_lips` | Hand detection confidence stays at 0.7 or more (0.5 detected lips as hands). | `config.MIN_HAND_DETECTION_CONFIDENCE` |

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

## `test_train_letters.py`
| Function | What it checks | Tests |
|---|---|---|
| `test_list_images_groups_by_folder_and_limits` | Images are grouped by folder in alphabetical order, non-images are ignored, and `limit` is respected. | `list_images` |
| `test_load_cache_reads_saved_landmarks_in_label_order` | Saved landmarks load in label order, with names and the skipped count; an empty label (Nothing) is fine. | `load_cache` |
| `test_load_cache_errors_without_files` | No cache files raises `ValueError`. | `load_cache` |
| `test_list_images_errors_on_empty_folder` | A folder with no images raises `ValueError`. | `list_images` |
| `test_mirror_swaps_hands_and_negates_x` | Mirroring moves the left hand into the right slot and flips x. | `mirror_vector` |
| `test_mirror_twice_gives_original` | Mirroring twice gives back the original vector. | `mirror_vector` |
| `test_augment_keeps_missing_hand_zero` | A missing hand stays exactly zero after augmentation. | `augment_vector` |
| `test_augment_vectors_counts` | `copies=2` gives three times the rows, with the labels kept. | `augment_vectors` |
| `test_load_own_letters_splits_whole_recordings` | Own recordings: frames without a hand are dropped, unknown folders ignored, whole files go to train/val/test (4.npy and 9.npy → test), never in two parts. | `load_own_letters` |
| `test_load_own_letters_without_folder` | A missing own-recordings folder gives empty parts. | `load_own_letters` |
| `test_letters_model_shape_and_probabilities` | Input (None, 126) → output (None, 35), and each row adds up to 1. | `build_letters_model` |

## `test_translator.py`
| Function | What it checks | Tests |
|---|---|---|
| `test_known_sign_returns_both_languages` | `thank_you` gives `("Thank you", "നന്ദി")`. | `Translator.translate` |
| `test_unknown_sign_raises_clear_error` | An unknown label raises `MissingSignError`. | `Translator.translate` |
| `test_every_configured_sign_has_a_translation` | Every sign in `config.SIGNS` is in `signs.json`. | `Translator.check_labels` |
| `test_check_labels_lists_missing` | The error message names the missing label. | `Translator.check_labels` |
| `test_entry_without_malayalam_is_rejected` | A JSON entry without `ml` is rejected. | `Translator.__init__` |
| `test_real_signs_have_non_empty_text` | Every sign except `nothing` has visible text. | `Translator.translate` |

## `test_llm.py`
No Ollama needed: `FakeClient` answers instead of the model.
| Function | What it checks | Tests |
|---|---|---|
| `reply(en, ml)` | Helper: the JSON text the model sends back. | used below |
| `FakeClient` | Helper: stands in for `OllamaClient` (answers from a dict, can fail or be "not running", records each call with its language). | used below |
| `wait_for(refiner, words, language, timeout)` | Helper: waits until the background thread has answered. | used below |
| `test_build_prompt` | English words become `"WATER WHERE ->"`; Malayalam words stay as they are. | `build_prompt` |
| `test_one_prompt_per_input_language` | There are English and Malayalam instructions, and they ask for the other language too. | `PROMPTS` |
| `test_parse_reply_gives_both_sentences` | A JSON answer gives `{"en", "ml"}`. | `parse_reply` |
| `test_parse_reply_cleans_fields` | Quotes, "Sentence:", extra lines, thinking tags and a json fence are removed. | `parse_reply` |
| `test_parse_reply_drops_bad_fields` | A "Malayalam" answer without Malayalam script, or a much-too-long answer, becomes `None` (the other field is kept). | `parse_reply` |
| `test_parse_reply_rejects_unusable_answers` | Not JSON, not an object, or both fields empty: `None`. | `parse_reply` |
| `test_refiner_gives_the_sentences_in_the_background` | The answer arrives from the thread; the same words are not asked twice. | `SentenceRefiner.request/result` |
| `test_refiner_keeps_languages_apart` | Malayalam words are sent as Malayalam and cached apart from English. | `SentenceRefiner.refine_now` |
| `test_refiner_off_or_unavailable_gives_none` | LLM off or Ollama missing: no sentence, right status. | `SentenceRefiner` |
| `test_refiner_error_keeps_raw_words_and_reports_it` | A connection error gives `None` and an error message. | `SentenceRefiner.refine_now` |
| `test_no_words_no_request` | Empty words are never sent. | `SentenceRefiner.refine_now` |
| `test_check_reports_ollama_not_running` | A closed port gives "not running". | `OllamaClient.check` |
| `test_engine_shows_llm_sentences_and_raw_words` | The page gets both LLM sentences, and the raw words as `signed` / `signed_ml`. | `Engine.lines/snapshot` |
| `test_engine_keeps_raw_malayalam_if_llm_gives_none` | When the Malayalam answer is rejected, the Malayalam line keeps the `signs.json` words. | `Engine.lines` |
| `test_engine_without_llm_shows_raw_words` | Without a refiner, `english` = the raw words and the state is `off`. | `Engine` |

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

## `test_web_server.py`
Uses the engine in demo mode (no model, no webcam) with `data_dir` in pytest's temporary folder (never the real `data/`), and a server on a free port.

| Function | What it checks | Tests |
|---|---|---|
| `FakeSpeaker` | Helper: stands in for `Speaker` and remembers what it was asked to say. | used below |
| `request(url, method, headers)` | Helper: sends one HTTP request. Output: `(status, body)`. | used below |
| `engine`, `server` | Fixtures: a demo `Engine`; a running server and its URL. | used below |
| `test_status_camera_off` / `test_status_paused` | Camera off and paused show the grey "off" level. | `gesture_status` |
| `test_status_collecting` | Shows "Collecting frames n/30" until the window is full. | `gesture_status` |
| `test_status_idle_label_is_waiting` | `nothing` shows "Waiting for a gesture". | `gesture_status` |
| `test_status_confident_sign` / `test_status_unsure_sign` | Above the threshold is "good", below is "busy". | `gesture_status` |
| `test_status_demo_reports_hands` | Demo mode still reports detected hands. | `gesture_status` |
| `FakeCap` | Helper: a fake webcam giving frames 1, 2, 3, … then failing. | used below |
| `test_full_speed_is_accepted_on_windows` | Windows accepts the no-throttling and priority settings. | `full_speed_on_windows` |
| `test_reader_skips_to_newest_frame` | After a slow moment the reader gives the newest frame, not the next queued one. | `LatestFrameReader` |
| `test_reader_never_returns_the_same_frame_twice` | No newer frame yet gives None. | `LatestFrameReader.latest` |
| `test_reader_reports_a_lost_camera` | A camera that stops gives None and `ok` False. | `LatestFrameReader` |
| `test_rate_meter_counts_real_frames` | 30 evenly spaced frames in a second gives 30 FPS. | `RateMeter` |
| `test_rate_meter_is_not_fooled_by_bursts` | 5 frames in a second (4 of them in a burst) gives 5 FPS, not hundreds. | `RateMeter` |
| `test_static_root_is_index` | `/` serves `index.html`. | `static_path` |
| `test_static_blocks_files_outside_web_dir` | `/../config.py` can't be downloaded. | `static_path` |
| `test_static_serves_malayalam_font` | The font URL maps to `assets/fonts`. | `static_path` |
| `test_simulate_adds_demo_sign` | Simulate adds "Hello / നമസ്കാരം" marked as demo. | `Engine.simulate`, `snapshot` |
| `test_clear_keeps_history_reset_clears_all` | Clear keeps the history; reset empties it. | `Engine.clear`, `reset` |
| `test_real_sign_records_confidence` | A recognised sign keeps its confidence and isn't marked demo. | `Engine.add_sign` |
| `test_signs_list_skips_idle` | The vocabulary has no `nothing` entry. | `Engine.signs` |
| `test_http_serves_page` | `GET /` returns the page. | handler |
| `test_http_state_and_simulate` | A POST changes what `/api/state` returns. | handler |
| `test_http_speak_uses_sentence` | `/api/speak` passes both languages to the speaker. | handler, `Engine.speak` |
| `test_http_rejects_post_from_other_sites` | A POST from another website's origin gets 403. | handler |
| `test_http_unknown_action_and_missing_file` | Unknown actions and files give 404. | handler |
| `HAND`, `NO_HAND`, `record_sample(engine, features, start)` | Helpers: feature vectors with / without hands; runs one countdown + 30 frames. | used below |
| `test_count_samples_splits_own_and_imported` | Own and INCLUDE files are counted separately; other files are ignored. | `count_samples` |
| `test_recording_saves_a_sample_in_collect_data_format` | A sample is saved as `data/<sign>/0.npy`, (30, 126) float32, and the count updates. | `record_frame` |
| `test_recording_stops_after_the_target` | After the requested number it stops and says Finished. | `record_frame` |
| `test_recording_never_overwrites_existing_files` | With `7.npy` present the next file is `8.npy`. | `record_frame` |
| `test_sign_without_hands_is_not_saved` | A real sign without hands is not saved and is retried. | `record_frame` |
| `test_nothing_class_is_saved_without_hands` | `nothing` is saved even without hands. | `record_frame` |
| `test_countdown_frames_are_not_recorded` | Frames during the countdown are not part of a sample. | `record_frame` |
| `test_undo_deletes_only_this_sessions_newest_file` | Undo removes the page's newest file, never older recordings. | `undo_last_sample` |
| `test_stop_recording_keeps_saved_files` | Stop keeps what was saved. | `stop_recording` |
| `test_start_recording_rejects_bad_input` | Unknown sign, 0, 500 and "abc" are refused. | `start_recording` |
| `test_http_record_start_rejects_unknown_sign` | The API answers 400 with the reason and doesn't start the camera. | handler |
| `test_http_rejects_broken_json` | A broken JSON body gets 400. | handler |
| `test_spell_mode_is_default_when_only_letters_model_exists` | With only a letters model, the page starts in Spell mode and isn't in demo mode. | `Engine` |
| `test_spelling_a_known_word_gives_malayalam` | Spelling W-A-T-E-R (fake model) gives "WATER" / "വെള്ളം" and a history entry. | `spell_frame`, `lines` |
| `test_malayalam_spelling_sends_malayalam_words_to_the_llm` | With Malayalam letters, the spelled script goes to the LLM as Malayalam; both lines show its sentences and `signed` / `signed_ml` keep the raw words. | `Engine.lines`, `llm_language` |
| `test_space_backspace_and_clear` | Backspace deletes a letter, Space ends the word, Clear empties the text. | `spell_space`, `spell_backspace`, `clear` |
| `test_repeat_letter_action` | The Repeat letter action turns "HEL" into "HELL". | `spell_repeat` |
| `test_record_page_records_a_letter_for_train_letters` | Recording "letter:W" saves `letters/W/0.npy` (not in the word folders), is counted, and Undo removes it. | `start_recording`, `record_frame`, `undo_last_sample` |
| `test_record_page_rejects_unknown_letters` | A letter the model doesn't have, or any letter without a letters model, is refused. | `start_recording` |
| `test_letter_debug_lists_top_letters_and_slots` | `letter_debug` lists the most likely letters in order and the filled hand slots; no hand → empty list. | `letter_debug` |
| `test_spell_status_texts` | Spell-mode pill: no model → off; no hands → "Show a letter". | `spell_status` |
| `test_http_mode_switch` | `POST /api/mode` switches modes and rejects unknown modes with 400. | handler, `set_mode` |
| `test_engine_rejects_unknown_mode` | `Engine(mode="x")` raises `ValueError`. | `Engine` |
| `test_spelled_word_ended_by_hands_down_keeps_its_confidence` | The history shows the word's real confidence (99%), not 0%. | `spell_frame`, `add_word` |
| `test_spell_subtitle_shows_only_the_latest_words` | The spelled text is limited to `MAX_SENTENCE_WORDS` words, like Words mode. | `lines`, `snapshot` |
| `test_simulate_does_nothing_in_spell_mode` | Simulate adds nothing in Spell mode, where its sample words wouldn't be shown. | `simulate` |
| `test_session_collects_translations_with_times` | While recording, each translation is kept with its time; the state shows the session. | `start_session`, `_remember` |
| `test_stop_camera_ends_session_and_spelled_word` | Stop Camera ends the session and keeps a word that was still being spelled. | `stop_camera` |
| `test_http_full_recording_flow` | Start → translate → upload → listed with both languages → served whole and in a Range (206), bad range 416 → deleted → gone (404). | handler, engine |
| `test_http_upload_is_refused_when_wrong` | Wrong id, a non-video type and an empty upload are refused; no half files are left behind. | `receive_recording` |
| `test_http_upload_from_other_site_is_refused` | An upload from another website gets 403 and doesn't end the session. | `receive_recording` |
| `test_http_recording_files_are_protected` | `../config.py`, JSON files and a bad delete id are refused. | `do_GET`, `recordings/delete` |
| `test_translation_is_off_until_a_named_session_starts` | Translation is off at first; a named session switches it on. | `start_session` |
| `test_new_session_starts_with_empty_text` | The text stays after Stop Translation, and the next session starts empty. | `start_session`, `set_translating` |
| `test_stop_translation_ends_the_session_and_keeps_a_spelled_word` | Stop Translation ends the session; a word still being spelled is kept in it. | `set_translating`, `_end_session` |
| `test_stop_camera_switches_translation_off` | After Stop Camera, the next start needs a new name. | `stop_camera` |
| `test_start_session_rejects_bad_names` | Empty, blank, non-text and too-long names are refused and nothing starts. | `start_session` |
| `test_http_named_session_is_saved_with_its_name` | The name (tidied) is saved and listed; an empty name gets 400. | handler |

## `test_recordings.py`
| Function | What it checks | Tests |
|---|---|---|
| `test_new_id_uses_time_and_avoids_taken_ids` | Ids come from the time; a taken id (or an upload in progress) gets `-2`, `-3`. | `new_id` |
| `test_valid_id` | Only real ids pass; `../x`, file names and empty values don't. | `valid_id` |
| `test_video_extension` | webm/mp4 are accepted (with codecs), other types raise. | `video_extension` |
| `test_save_and_list_session` | The video is moved into place, the picture and JSON are written, and the text is joined in both languages. | `save_session`, `list_sessions` |
| `test_list_is_newest_first_and_skips_broken_files` | Newest first; broken JSON, a missing video and non-recording files are skipped. | `list_sessions` |
| `test_list_of_missing_folder_is_empty` | No folder yet → empty list. | `list_sessions` |
| `test_delete_session` | All files are deleted; a second delete returns False; a bad id raises. | `delete_session` |
| `test_recording_file_only_allows_recording_names` | Only video and picture names of recordings are served; JSON and `../` are not. | `recording_file` |
| `test_parse_range` | Ranges for seeking: start-end, open end, last N bytes, out of range (invalid), unsupported forms. | `parse_range` |
| `test_clean_name_tidies` / `test_clean_name_rejects` | Names are tidied (spaces, Malayalam kept, 60 characters max); empty, non-text and too-long names are refused. | `clean_name` |
| `test_saved_session_keeps_its_name` | The name is saved in the JSON and listed. | `save_session` |

## `test_speller.py`
| Function | What it checks | Tests |
|---|---|---|
| `test_letter_added_after_hold_only` | A letter is added only after being held for the hold time. | `Speller.update` |
| `test_held_letter_added_once` | Holding a letter for a long time adds it once. | `Speller.update` |
| `test_flicker_does_not_double_a_held_letter` | One stray frame of another letter doesn't let the held letter be added twice. | `Speller.update` |
| `test_low_confidence_is_ignored` | Predictions under the threshold add nothing. | `Speller.update` |
| `test_repeat_letter_after_short_hand_drop` | A short hand drop allows a double letter ("LL") without ending the word. | `Speller.update` |
| `test_different_letters_spell_a_word_and_gap_ends_it` | B-A-L then hands down gives the word "BAL"; the next letter starts a new word. | `Speller.update`, `text` |
| `test_backspace_and_reopen_previous_word` | Backspace deletes letters, then reopens the previous word. | `Speller.backspace` |
| `test_view_reports_progress` | The hold progress is reported for the progress bar. | `Speller.view` |
| `test_malayalam_for_known_and_unknown_words` | Known words get Malayalam; unknown words stay English. | `malayalam_for` |
| `test_brief_tracking_dropout_does_not_double_a_letter` | MediaPipe losing the hand for one frame doesn't add the held letter again. | `Speller.update` |
| `test_space_while_holding_does_not_re_add_the_letter` | Space while still showing a letter doesn't put it in the new word. | `Speller.finish_word` |
| `test_backspace_while_holding_does_not_re_add_the_letter` | A deleted letter that is still held isn't re-added until the hand is lowered. | `Speller.backspace` |
| `test_interrupt_stops_an_old_timer_ending_the_word` | After a pause, an old no-hands timer doesn't end the word. | `Speller.interrupt` |
| `test_word_confidence_is_its_least_sure_letter` | A word ended by lowering the hands gets its least sure letter's confidence, not 0. | `Speller.finish_word` |
| `test_backspace_keeps_confidences_in_step` | Letter confidences stay in step with the text through Backspace and reopening a word. | `Speller.backspace` |
| `test_view_shows_only_the_latest_words` | The spell bar shows only the latest words (the current word counts as one). | `Speller.view` |
| `test_repeat_letter_by_relaxing_the_hand` | Relaxing the hand in view for 0.5 s lets the same letter be added again ("LL"). | `Speller.update` |
| `test_short_confidence_dip_does_not_double_a_letter` | A confidence dip shorter than `RELAX_SECONDS` doesn't add the held letter again. | `Speller.update` |
| `test_repeat_letter_button` | Repeat letter doubles the last letter; does nothing on an empty word. | `Speller.repeat_letter` |
| `test_http_frame_is_empty_while_camera_off` | `/frame.jpg` answers 204 (no frame) while the camera is off. | handler |
| `test_wait_for_frame_gives_only_newer_frames` | A frame is returned only if it is newer than the one the page has. | `Engine.wait_for_frame` |

## `test_web_app.py`
| Function | What it checks | Tests |
|---|---|---|
| `test_status_while_collecting_frames` | Shows "Collecting frames n/30" until the window is full. | `status_text` |
| `test_status_waiting_when_idle` | `nothing` shows "Waiting for a sign...". | `status_text` |
| `test_status_confident_sign_is_good` | A confident sign shows its name and % and is marked good. | `status_text` |
| `test_status_unsure_sign_is_not_good` | Below the threshold it isn't marked good. | `status_text` |
| `test_status_demo_mode` | Demo mode always shows the demo message. | `status_text` |
| `test_subtitles_show_both_languages` | Both the English and the Malayalam text appear. | `subtitles_html` |
| `test_subtitles_placeholder_when_empty` | An empty sentence shows the placeholder. | `subtitles_html` |
| `test_subtitles_escape_html` | Text can't inject HTML into the page. | `subtitles_html` |
| `test_load_model_without_model_gives_demo` | An empty models folder gives demo mode with `config.SIGNS`. | `load_model` |
