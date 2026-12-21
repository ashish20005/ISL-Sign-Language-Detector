# web/ — the SignBridge website page

## Purpose
The page the browser shows. It **does not recognise signs**: the webcam, MediaPipe and the LSTM all run in Python in [`src/web_server.py`](../src/README.md#web_serverpy-the-signbridge-website), which also serves these files. Plain HTML, CSS and JavaScript: no frameworks, no CDN, no web fonts, so it works offline.

**Run:** `.venv\Scripts\python src\web_server.py`, then open http://localhost:8000.

## Contents
| File | One-line description |
|---|---|
| `index.html` | The five pages (Home, Translator, Record, History, About) in one file; only one is shown at a time. |
| `style.css` | All styling: colours, cards, buttons, the full-screen view, and smaller-screen layouts. The Malayalam font is loaded from `/fonts/` (the project's own Noto Sans Malayalam). |
| `app.js` | Polls the server, draws the page, and sends button presses. |

## Pages (`#home`, `#translator`, `#record`, `#history`, `#about` in the address)
* **Home**: what ISL is and how the pipeline works. Any key goes to the Translator.
* **Translator**: a **Spell letters / Sign words** switch. In **Spell** mode, a subtitle bar at the bottom of the video shows the spelled words, the word being built (underlined) and the letter being held, with a bar that fills up until the letter is added (green = added). **Space** and **Backspace** buttons (or keys) fix mistakes; **Repeat letter** doubles the last letter. Then come the live video with hand skeletons, gesture status, camera/translation buttons, the sentence in English or Malayalam (the switch only changes the display, never the camera), Copy, Speak, Clear, detail tiles and the session history. **Full screen** shows the video with a subtitle and a toolbar (Esc to leave).
  **Named translations:** **Start Camera** or **Start Translation** (buttons or full-screen toolbar) first asks for a **name** (prefilled "Translation N"; Cancel = nothing starts). Every new translation starts **empty**; it never continues the previous one. **Stop Translation** saves it and keeps the camera on, so the next **Start Translation** asks for a new name. **Stop Camera** saves it too. **Session recording:** each translation is recorded. A red **REC 00:00** timer runs at the top right of the video, and a "Recording" card with the live text sits at the top of the History list. **Stop Camera** (any stop button) stops the timer ("Saving…"), uploads the video, and the saved session appears in the **History** list on the left: a picture, the length, the date, and the text in English and Malayalam. Clicking it opens the **player**: the video, a subtitle under it that follows the video, the translations with their times (click one to jump there, and the current one is highlighted), the full text, Copy, Download and Delete. Closing the page while recording asks first. Starting the camera from the Record page doesn't record a session.
* **Record**: records training samples for `train.py`, and (under "Letters" in the list, when the letters model exists) letter samples of your own hands for `train_letters.py`. Pick a sign or letter and how many samples, press **Start recording**: a countdown, then a red **REC** bar while 30 frames are captured, then the next sample. Shows hands in view, the result of each sample (saved / not saved because hands weren't visible), **Undo last sample**, and a table of samples per sign with progress to 30.
* **History**: the saved **Recordings** (same cards and player as the sidebar), and below them every **translated sign** since the server started, with search, Copy all, Download .txt and Clear (Clear only empties this sign log; it never deletes recordings).
* **About**: pipeline, vocabulary (from `signs.json`) and team.

Without a trained model the page says **Demo mode** everywhere, and **Simulate a sign** adds sample words marked "demo", so sample data is never mistaken for real recognition.

## `app.js`
| Function | What it does | Inputs | Output | Called by |
|---|---|---|---|---|
| `ICONS`, `FLAGS` | Inline SVG icons (Lucide style) and the UK/India flags. | constants | — | `icon`, `flag`, `renderIcons` |
| `icon(name)` | Makes one SVG icon element. | icon name | SVG element | `render`, `historyItem`, `renderIcons` |
| `flag(code)` | Makes a flag element. | `"gb"` or `"in"` | span element | `historyItem` |
| `renderIcons(root)` | Replaces `<i data-icon>` / `data-flag` placeholders in the HTML. | element | none | `setup` |
| `el(tag, attrs, ...children)` | Small DOM builder; text is never parsed as HTML (safe). | tag, attributes, children | element | many |
| `pollLoop()` | Calls `poll()` forever: every 100 ms while recording or spelling with the camera on (smooth countdown / letter progress), else every 250 ms. | none | never returns | `setup` |
| `poll()` | `GET /api/state`, then `render()`; shows a banner if the server stopped. | none | none | `pollLoop` |
| `action(name, body)` | `POST /api/<name>` for a button (optional JSON `body`), then `render()`; shows the server's error message if it refuses. | action name, object | server reply | button handlers |
| `sleep(ms)` | Waits (Promise). | milliseconds | Promise | `videoLoop` |
| `videoLoop()` | The live video: fetches the newest frame (`/frame.jpg?after=<id>`), decodes it off the main thread and draws it on every visible `canvas[data-video]` (Translator and Record pages), again and again while the camera is on. Old frames are skipped, so the picture never lags; it pauses while the tab is hidden and retries if the server hiccups. | none | none | `render` (when the camera turns on) |
| `sentence()` | The running sentence in the chosen language. | none | str | `render`, copy buttons |
| `clock(iso)` | ISO time → local clock time. | str | str | `historyItem`, `historyText` |
| `gestureName(label)` | `"thank_you"` → `"THANK YOU"`. | str | str | `render` |
| `setPill(pill, level, text)` | Sets a status pill's colour and text. | element, level, str | none | `render` |
| `render()` | Redraws everything from the latest state (video on/off, pills, buttons, output, details). Under the sentence it shows the raw words of the chosen language (`signed` or `signed_ml`, "Signed: …") when the LLM rewrote them, and a one-line LLM status (`#llm-note`). | none | none | `poll`, `action`, language switch |
| `renderSpellDebug(d)` | Spell mode debug line under the buttons: top 3 letters with % and which hand slots are filled. | `state.spell_debug` | none | `renderSpell` |
| `renderSpell(s)` | Spell mode: shows or hides the spell-only controls, hides "Simulate a sign" (Words mode only), sets the demo banner text for the mode, highlights the mode switch and the English/Malayalam letters switch (shown only when both letter models exist), and fills the spell bar (in Malayalam script with Malayalam letters; the held-letter chip shows e.g. "ക Ka") (words, current word, held letter + progress). | state | none | `render` |
| `signName(sample)` | Display name of a sign (`nothing` has no English text). | sample entry | str | `renderRecord`, `renderRecordTable` |
| `renderRecord()` | Record page: sign list (Words and Letters groups), countdown / REC overlay on the video, hands pill, buttons, message, totals. | none | none | `render` |
| `renderRecordTable()` | Table of samples per sign with progress bars. | none | none | `renderRecord` (when counts change) |
| `historyItem(h, wide)` | One translated-sign row on the History page. | history entry, bool | element | `renderHistory` |
| `renderHistory()` | Redraws the History page's sign log, only when it changed. | none | none | `render`, search box |
| `askName()` / `finishName(value)` | Shows the "Name this translation" dialog / closes it. An empty name is refused in the dialog; Esc or Cancel give `null`. | none / str or null | Promise of name or null | `startNamedTranslation` |
| `startNamedTranslation()` | Start Camera / Start Translation: asks the name, then starts the camera if needed; the recorder and the session start on the next frame. | none | Promise | start buttons |
| `recordingName(r)` | The recording's name (`"Untitled translation"` for older ones). | recording | str | cards, player |
| `pickMimeType()` | The best video format the browser can record (webm VP9/VP8, or mp4). | none | str | `startRecording` |
| `mmss(seconds)` / `dateTime(iso)` | `83` → `"01:23"` / ISO time → `"15 Dec 2026, 16:30"`. | number / str | str | timer, cards, player |
| `drawForRecording(bitmap)` | Copies each video frame onto an off-screen canvas that the recorder films (so recording continues on other pages); starts the recorder on the first frame. | ImageBitmap | none | `videoLoop` |
| `startRecording()` | Waits for the previous upload, calls `session/start` with the name (the server clears the text and starts translating), starts MediaRecorder and the timer. | none | Promise | `drawForRecording` |
| `updateTimer()` | Updates the REC timer and the sidebar's live card. | none | none | interval while recording |
| `stopRecording()` | Stops the recorder and uploads the video to `/api/session/stop` (after the last piece of data). A new recording waits for this upload. | none | none | `render` (translation or camera off), `startRecording` |
| `renderLiveRecording()` | Shows or hides the "Recording" card with the live text. | none | none | `render`, start/stop |
| `loadRecordings()` / `renderRecordings()` | Fetches `/api/recordings` / redraws the sidebar and History-page lists when they changed. | none | none | `setup`, after save and delete |
| `recordingCard(r)` | One recording: picture with length, date, count, English and Malayalam text; click → player. | recording | button element | `renderRecordings` |
| `openPlayer(id)` | Opens the player dialog for a recording. | id | none | card click |
| `seekTo(t)` | Jumps the video to `t` seconds and plays. | seconds | none | translation list |
| `updatePlayerCaption()` | The subtitle under the video (translations up to now, in the chosen language) and the highlighted list row. | none | none | `timeupdate`, `seeked`, language switch |
| `releaseVideo()` / `closePlayer()` | Stops the video and lets go of its file at once (Windows can't delete an open file) / closes the player. | none | none | close button, Esc, Delete |
| `deletePlaying()` | Asks, then deletes the open recording. | none | Promise | Delete button |
| *(video events)* | Browser-recorded videos often don't store their length: on `loadedmetadata` the player jumps far past the end once to find it, then back to 0 (`fixingDuration`). | — | — | the player |
| `toast(msg)` | Short message at the bottom of the screen. | str | none | many |
| `copyText(text)` | Copies to the clipboard. | str | none | Copy buttons |
| `historyText()` | History as tab-separated text. | none | str | Copy all, Download |
| `enterFull()` / `exitFull()` | Full-screen video view on / off. | none | none | Full screen / exit buttons, Esc |
| `route()` | Shows the page named in the address `#hash`. | none | none | `setup`, `hashchange` |
| `setup()` | Wires every button (including the mode switch, the Space/Backspace keys in Spell mode (a focused button is blurred so Space can't press it again; keys are left alone while the player is open), the player buttons, and the "leave page while recording?" question), loads the recordings and starts polling. | none | none | end of the file |
