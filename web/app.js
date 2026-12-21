/*
 * SignBridge page logic.
 *
 * The page never recognises signs itself. It:
 *   1. asks the Python server for the current state (GET /api/state) 4x a second,
 *   2. shows the webcam by fetching the newest frame again and again and
 *      drawing it on a <canvas> (GET /frame.jpg),
 *   3. sends button presses to the server (POST /api/<action>).
 * Everything is plain JavaScript: no frameworks, no internet needed.
 */

"use strict";

// ------------------------------------------------------------------ icons
// Line icons (Lucide style, ISC licence) drawn as inline SVG, so nothing is downloaded.
const SCAN = '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>';
const ICONS = {
  hand: '<path d="M18 11V6a2 2 0 0 0-4 0"/><path d="M14 10V4a2 2 0 0 0-4 0v2"/><path d="M10 10.5V6a2 2 0 0 0-4 0v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/>',
  camera: '<path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3z"/><circle cx="12" cy="13" r="3"/>',
  "camera-off": '<path d="m2 2 20 20"/><path d="M7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16"/><path d="M9.5 4h5L17 7h3a2 2 0 0 1 2 2v7.5"/><path d="M14.12 15.12A3 3 0 1 1 9.88 10.88"/>',
  square: '<rect x="4" y="4" width="16" height="16" rx="2"/>',
  record: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4.5" fill="currentColor"/>',
  play: '<path d="M7 4v16l13-8z"/>',
  copy: '<rect x="8" y="8" width="14" height="14" rx="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/>',
  volume: '<path d="M11 4.7a.7.7 0 0 0-1.2-.5L6.4 7.6A1.4 1.4 0 0 1 5.4 8H3a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h2.4a1.4 1.4 0 0 1 1 .4l3.4 3.4a.7.7 0 0 0 1.2-.5z"/><path d="M16 9a5 5 0 0 1 0 6"/><path d="M19.36 18.36a9 9 0 0 0 0-12.72"/>',
  eraser: '<path d="m7 21-4.3-4.3c-1-1-1-2.5 0-3.4l9.6-9.6c1-1 2.5-1 3.4 0l5.6 5.6c1 1 1 2.5 0 3.4L13 21"/><path d="M22 21H7"/><path d="m5 11 9 9"/>',
  sparkles: '<path d="M9.94 15.5A2 2 0 0 0 8.5 14.06l-6.14-1.58a.5.5 0 0 1 0-.96L8.5 9.94A2 2 0 0 0 9.94 8.5l1.58-6.14a.5.5 0 0 1 .96 0l1.58 6.14a2 2 0 0 0 1.44 1.44l6.14 1.58a.5.5 0 0 1 0 .96l-6.14 1.58a2 2 0 0 0-1.44 1.44l-1.58 6.14a.5.5 0 0 1-.96 0z"/><path d="M20 3v4"/><path d="M22 5h-4"/><path d="M4 17v2"/><path d="M5 18H3"/>',
  maximize: SCAN,
  minimize: '<path d="M8 3v3a2 2 0 0 1-2 2H3"/><path d="M21 8h-3a2 2 0 0 1-2-2V3"/><path d="M3 16h3a2 2 0 0 1 2 2v3"/><path d="M16 21v-3a2 2 0 0 1 2-2h3"/>',
  history: '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l4 2"/>',
  "rotate-ccw": '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/>',
  trash: '<path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2"/>',
  clock: '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
  languages: '<path d="m5 8 6 6"/><path d="m4 14 6-6 2-3"/><path d="M2 5h12"/><path d="M7 2h1"/><path d="m22 22-5-10-5 10"/><path d="M14 18h6"/>',
  flask: '<path d="M10 2v7.53a2 2 0 0 1-.21.9L4.72 20.55a1 1 0 0 0 .9 1.45h12.76a1 1 0 0 0 .9-1.45l-5.07-10.13a2 2 0 0 1-.21-.9V2"/><path d="M8.5 2h7"/><path d="M7 16h10"/>',
  gauge: '<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
  "scan-text": SCAN + '<path d="M7 8h8"/><path d="M7 12h10"/><path d="M7 16h6"/>',
  "scan-search": SCAN + '<circle cx="12" cy="12" r="3"/><path d="m16 16-1.9-1.9"/>',
  book: '<path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H19a1 1 0 0 1 1 1v18a1 1 0 0 1-1 1H6.5a1 1 0 0 1 0-5H20"/><path d="M8 7h8"/><path d="M8 11h6"/>',
  "wifi-off": '<path d="M12 20h.01"/><path d="M8.5 16.43a5 5 0 0 1 7 0"/><path d="M5 12.86a10 10 0 0 1 5.17-2.69"/><path d="M19 12.86a10 10 0 0 0-2-1.52"/><path d="M2 8.82a15 15 0 0 1 4.18-2.64"/><path d="M22 8.82a15 15 0 0 0-11.29-3.76"/><path d="m2 2 20 20"/>',
  "shield-check": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
  x: '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
  video: '<path d="m16 13 5.22 3.48a.5.5 0 0 0 .78-.42V7.9a.5.5 0 0 0-.78-.42L16 11"/><rect x="2" y="6" width="14" height="12" rx="2"/>',
  type: '<path d="M4 7V4h16v3"/><path d="M9 20h6"/><path d="M12 4v16"/>',
  space: '<path d="M22 17v1c0 .5-.5 1-1 1H3c-.5 0-1-.5-1-1v-1"/>',
  repeat: '<path d="m17 2 4 4-4 4"/><path d="M3 11v-1a4 4 0 0 1 4-4h14"/><path d="m7 22-4-4 4-4"/><path d="M21 13v1a4 4 0 0 1-4 4H3"/>',
  backspace: '<path d="M10 5a2 2 0 0 0-1.34.52l-5.6 5.6a1.25 1.25 0 0 0 0 1.76l5.6 5.6A2 2 0 0 0 10 19h10a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2z"/><path d="m12 9 6 6"/><path d="m18 9-6 6"/>',
  download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/><path d="M12 15V3"/>',
};

// Flags as tiny SVGs (emoji flags don't show on Windows)
const FLAGS = {
  gb: '<svg viewBox="0 0 60 30" preserveAspectRatio="none"><rect width="60" height="30" fill="#012169"/><path d="M0 0l60 30M60 0L0 30" stroke="#fff" stroke-width="6"/><path d="M0 0l60 30M60 0L0 30" stroke="#C8102E" stroke-width="2"/><path d="M30 0v30M0 15h60" stroke="#fff" stroke-width="10"/><path d="M30 0v30M0 15h60" stroke="#C8102E" stroke-width="6"/></svg>',
  in: '<svg viewBox="0 0 30 20" preserveAspectRatio="none"><rect width="30" height="20" fill="#fff"/><rect width="30" height="6.67" fill="#FF9933"/><rect y="13.33" width="30" height="6.67" fill="#138808"/><circle cx="15" cy="10" r="2.6" fill="none" stroke="#000080" stroke-width=".7"/><circle cx="15" cy="10" r=".6" fill="#000080"/></svg>',
};

/** Make an SVG icon element by name. */
function icon(name) {
  const tpl = document.createElement("template");
  tpl.innerHTML = `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${ICONS[name] || ""}</svg>`;
  return tpl.content.firstChild;
}

/** Make a flag element ("gb" or "in"). */
function flag(code) {
  const span = document.createElement("span");
  span.className = "flag";
  span.innerHTML = FLAGS[code];
  return span;
}

/** Replace every <i data-icon="..."> and <span data-flag="..."> placeholder. */
function renderIcons(root = document) {
  root.querySelectorAll("i[data-icon]").forEach((i) => i.replaceWith(icon(i.dataset.icon)));
  root.querySelectorAll("[data-flag]").forEach((s) => { s.innerHTML = FLAGS[s.dataset.flag]; });
}

/** Small DOM builder: el("div", {class: "x"}, child, "text", ...). Text is never parsed as HTML. */
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
}

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

// ------------------------------------------------------------------ app state
let state = null;            // last answer from /api/state
let lang = localStorage.getItem("signbridge-lang") === "ml" ? "ml" : "en";
let historyKey = "";         // to redraw the history only when it changed
let videoOn = false;
let videoLoopRunning = false;
let frameId = 0;           // id of the last frame drawn

// ------------------------------------------------------------------ talking to the server
/** Ask the server for the current state and redraw the page. */
async function poll() {
  try {
    const res = await fetch("/api/state", { cache: "no-store" });
    state = await res.json();
    $("#offline-banner").hidden = true;
    render();
  } catch {
    $("#offline-banner").hidden = false;
  }
}

/**
 * Poll forever: 10x a second while recording (smooth countdown and REC bar)
 * or spelling with the camera on (smooth letter progress bar), else 4x.
 */
async function pollLoop() {
  while (true) {
    await poll();
    const fast = state && (state.recording || (state.mode === "spell" && state.camera_on));
    await sleep(fast ? 100 : 250);
  }
}

/**
 * Send a button press, e.g. action("clear"), then redraw with the new state.
 * `body` (optional) is sent as JSON, e.g. action("record/start", {sign: "hello", count: 30}).
 */
async function action(name, body) {
  try {
    const options = { method: "POST" };
    if (body !== undefined) {
      options.headers = { "Content-Type": "application/json" };
      options.body = JSON.stringify(body);
    }
    const res = await fetch(`/api/${name}`, options);
    const data = await res.json();
    if (!res.ok) { toast(data.error || "That didn't work"); return data; }
    if (data.state) { state = data.state; render(); }
    if (name === "speak" && !data.result) toast("Nothing to speak, or already speaking");
    return data;
  } catch {
    toast("The translator server is not reachable");
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/**
 * The live video. Ask the server for a frame newer than the last one drawn,
 * decode it off the main thread (createImageBitmap), draw it, repeat.
 * Because the server always answers with the NEWEST frame, a slow moment in
 * the browser just skips frames instead of making the video lag behind.
 */
async function videoLoop() {
  if (videoLoopRunning) return;
  videoLoopRunning = true;
  const canvases = [...$$("canvas[data-video]")];      // Translator page + Record page
  canvases.forEach((c) => { c.hidden = false; });
  while (state && state.camera_on) {
    if (document.hidden) { await sleep(300); continue; }   // tab in background: rest
    try {
      const res = await fetch(`/frame.jpg?after=${frameId}`, { cache: "no-store" });
      if (res.status !== 200) { await sleep(50); continue; }  // 204: no new frame yet
      frameId = Number(res.headers.get("X-Frame-Id")) || 0;
      const bitmap = await createImageBitmap(await res.blob());
      if (recorder || wantRecording) drawForRecording(bitmap);   // session recording
      for (const canvas of canvases) {
        if (canvas.offsetParent === null) continue;        // its page isn't shown: skip
        if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
          canvas.width = bitmap.width;
          canvas.height = bitmap.height;
        }
        canvas.getContext("2d").drawImage(bitmap, 0, 0);
      }
      bitmap.close();
    } catch {
      await sleep(500);                                       // server busy or restarting
    }
  }
  canvases.forEach((c) => { c.hidden = true; });
  videoLoopRunning = false;
}

// ------------------------------------------------------------------ drawing the page
/** The running sentence in the chosen language. */
function sentence() {
  if (!state) return "";
  return lang === "ml" ? state.malayalam : state.english;
}

/** Format an ISO time as a local clock time, like the screenshots. */
function clock(iso) {
  return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

/** Turn a label like "thank_you" into "THANK YOU". */
function gestureName(label) {
  return label.replace(/_/g, " ").toUpperCase();
}

/** Set a pill's colour class and text. */
function setPill(pill, level, text) {
  pill.classList.remove("ok", "warn", "good", "off", "busy");
  pill.classList.add(level);
  pill.lastElementChild.textContent = text;
}

/** Redraw everything from `state`. Called after every poll and every button press. */
function render() {
  if (!state) return;
  const s = state;
  const text = sentence();

  // header pill + home page note
  setPill($("#model-pill"), s.demo ? "warn" : "ok", s.demo ? "Demo mode · no model" : "AI Translator Ready");
  $("#how-note").textContent = s.demo
    ? "No trained model is loaded yet, so the translator runs in demo mode: translations are clearly labelled sample data."
    : "A trained model is loaded: translations come from live recognition of your signs.";
  $$("[data-demo-only]").forEach((n) => { n.hidden = !s.demo; });

  // camera + video
  [$("#camera-pill"), ...$$("[data-camera-pill]")].forEach((p) =>
    setPill(p, s.camera_on ? "ok" : "off", s.camera_on ? "Camera live" : "Camera off"));
  if (s.camera_on && !videoOn) videoLoop();         // the loop ends by itself when the camera stops
  videoOn = s.camera_on;
  // Stop Translation or Stop Camera (any button) ends the recording
  if (recorder && (!s.camera_on || !s.translating)) stopRecording();
  if (!s.camera_on && s.error) wantRecording = false;   // the camera could not start
  renderLiveRecording();
  $$("[data-live-badge]").forEach((b) => b.classList.toggle("on", s.camera_on));
  $$("[data-stage-hint]").forEach((hint) => {
    hint.hidden = (s.camera_on && s.hands > 0) || !!s.recording;
    hint.textContent = s.camera_on ? "Position yourself in front of the camera" : "Press Start Camera to begin";
  });
  $$("[data-fps]").forEach((f) => {
    f.textContent = s.camera_on ? `${s.fps.toFixed(0)} FPS · ${s.delay_ms} ms delay` : "";
  });
  $$("[data-camera-start]").forEach((b) => { b.disabled = s.camera_on; });
  $$("[data-camera-stop]").forEach((b) => { b.disabled = !s.camera_on; });
  $("#camera-error").hidden = !s.error;
  $("#camera-error").textContent = s.error;

  // gesture status pills (normal + full screen)
  $$("[data-status-pill]").forEach((p) => setPill(p, s.status_level, s.status));

  // buttons
  $("#start-camera").disabled = s.camera_on;
  $("#stop-camera").disabled = !s.camera_on;
  const tbtn = $("#toggle-translate");
  tbtn.className = `btn ${s.translating ? "btn-danger" : "btn-primary"}`;
  tbtn.querySelector(".icon").replaceWith(icon(s.translating ? "square" : "play"));
  tbtn.querySelector("span").textContent = s.translating ? "Stop Translation" : "Start Translation";
  const tbCam = $("#tb-camera");
  tbCam.replaceChildren(icon(s.camera_on ? "camera-off" : "camera"));
  tbCam.title = s.camera_on ? "Stop camera" : "Start camera";
  const tbTr = $("#tb-translate");
  tbTr.replaceChildren(icon(s.translating ? "square" : "play"));
  tbTr.title = s.translating ? "Stop translation" : "Start translation";
  $$("[data-speak]").forEach((b) => { b.disabled = !s.speech || !s.english; });
  $$("[data-speak]").forEach((b) => { if (!s.speech) b.title = "No text-to-speech voice on this computer"; });

  // language switches
  $$("[data-lang-switch] button").forEach((b) => b.classList.toggle("active", b.dataset.lang === lang));

  // output text
  const spelling = s.mode === "spell";
  const out = $("#output-text");
  out.lang = lang;
  out.textContent = text || (!s.camera_on ? "Your translation will appear here"
    : spelling ? "Spell a word with letter signs…" : "Sign in front of the camera…");
  out.classList.toggle("placeholder", !text);
  // LLM (src/llm.py): show the raw words under the sentence, so nothing it
  // changed is hidden, and a one-line status of the language model.
  const signed = $("#output-signed");
  const raw = lang === "ml" ? s.signed_ml : s.signed;   // the raw words in the chosen language
  const rewritten = !!raw && text !== raw;
  signed.hidden = !rewritten;
  signed.lang = lang;
  signed.textContent = rewritten ? `Signed: ${raw}` : "";
  const note = $("#llm-note");
  const llm = s.llm || { state: "off" };
  note.textContent = {
    off: "",
    unavailable: `Sentence AI off: ${llm.message} (showing the raw words).`,
    busy: `Sentence AI (${llm.model}): writing the sentence…`,
    ready: `Sentence AI (${llm.model}) on: the English and Malayalam sentences are written by the local LLM.`,
  }[llm.state] || "";
  note.classList.toggle("warn", llm.state === "unavailable");
  $("#full-caption").textContent = spelling ? "" : text;   // Spell mode uses the spell bar
  $("#full-caption").lang = lang;

  renderSpell(s);

  // detail tiles
  const last = s.last;
  $("#d-gesture").textContent = spelling ? (s.spell.letter || "—")
    : last ? gestureName(last.label) : "—";
  $("#d-lang").replaceChildren(lang === "ml" ? el("span", { lang: "ml" }, "മലയാളം") : "English",
                               lang === "ml" ? " (Malayalam)" : "");
  $("#d-sentence").textContent = s.english || "—";
  const conf = $("#d-confidence");
  if (spelling && s.spell.letter) {
    conf.textContent = `${Math.round(s.spell.confidence * 100)}%`; conf.classList.remove("soft");
  } else if (!last) { conf.textContent = "—"; conf.classList.add("soft"); }
  else if (last.confidence == null) { conf.textContent = "Not supplied by demo data"; conf.classList.add("soft"); }
  else { conf.textContent = `${Math.round(last.confidence * 100)}%`; conf.classList.remove("soft"); }

  // translation status
  let tr = ["off", "Idle"];
  if (text) tr = ["good", "Translated"];
  else if (s.camera_on && s.translating) tr = ["busy", "Listening"];
  else if (!s.translating) tr = ["off", "Paused"];
  setPill($("#translation-pill"), ...tr);

  renderHistory();
  renderRecord();
}

// ------------------------------------------------------------------ session recording
/*
 * Start Camera (Translator page) -> the video is recorded in the browser with
 * MediaRecorder, a timer runs on the video. Stop Camera -> the video is
 * uploaded to the server, which saves it with every translation made during
 * it (src/recordings.py). The History list shows the saved recordings; a
 * click opens the player with the video and its translations.
 */
let recCanvas = null;          // off-screen canvas the recorder films (works on every page)
let recorder = null;           // the MediaRecorder while a session is recorded
let recMime = "";
let recChunks = [];
let recSessionId = null;
let recStartedAt = 0;          // performance.now() when recording started
let recTimer = null;
let wantRecording = false;     // Start Camera was pressed: record once frames arrive
let recStarting = false;
let saving = Promise.resolve();   // the previous video's upload (a new one waits for it)
let savingNow = false;
let recordings = [];           // saved sessions from /api/recordings, newest first
let recordingsKey = "";
let playing = null;            // the recording open in the player
let pendingName = "";          // name typed for the translation about to start
let sessionName = "";          // name of the translation being recorded
let fixingDuration = false;

/** The best video format this browser can record (or "" if it can't record). */
function pickMimeType() {
  if (!window.MediaRecorder) return "";
  return ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"]
    .find((t) => MediaRecorder.isTypeSupported(t)) || "";
}

/** Seconds -> "01:23" (or "1:02:03" from one hour). */
function mmss(seconds) {
  const t = Math.max(0, Math.floor(seconds));
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
  const two = (n) => String(n).padStart(2, "0");
  return h ? `${h}:${two(m)}:${two(s)}` : `${two(m)}:${two(s)}`;
}

/** ISO time -> "15 Dec 2026, 16:30". */
function dateTime(iso) {
  return new Date(iso).toLocaleString([], { day: "numeric", month: "short", year: "numeric",
                                            hour: "2-digit", minute: "2-digit" });
}

/** Copy one video frame onto the recorder's canvas; starts the recorder on the first frame. */
function drawForRecording(bitmap) {
  if (!recCanvas) recCanvas = document.createElement("canvas");
  // The size is fixed while recording (a size change mid-video breaks some players)
  if (!recorder && (recCanvas.width !== bitmap.width || recCanvas.height !== bitmap.height)) {
    recCanvas.width = bitmap.width;
    recCanvas.height = bitmap.height;
  }
  recCanvas.getContext("2d").drawImage(bitmap, 0, 0, recCanvas.width, recCanvas.height);
  if (wantRecording && !recorder && !recStarting) startRecording();
}

/** Start recording a session (called once the first camera frame is drawn). */
async function startRecording() {
  recStarting = true;
  wantRecording = false;
  try {
    await saving;                                  // the previous video is saved first
    if (!state || !state.camera_on) return;        // the camera was stopped meanwhile
    const mime = pickMimeType();
    // starts the named translation on the server (fresh, empty text)
    const data = await action("session/start", { name: pendingName });
    if (!data || !data.ok || !data.state || !data.state.session_id) return;
    sessionName = data.state.session_name || pendingName;
    if (!mime) { toast("This browser can't record video, so this translation won't be saved"); return; }
    const r = new MediaRecorder(recCanvas.captureStream(30), { mimeType: mime, videoBitsPerSecond: 2500000 });
    recChunks = [];
    r.ondataavailable = (e) => { if (e.data && e.data.size) recChunks.push(e.data); };
    r.start(1000);                                 // a piece every second
    recorder = r;
    recMime = mime;
    recSessionId = data.state.session_id;
    recStartedAt = performance.now();
    $("#rec-timer").classList.remove("saving");
    $("#rec-timer").hidden = false;
    updateTimer();
    recTimer = setInterval(updateTimer, 250);
    renderLiveRecording();                         // show the "Recording" card at once
    if (!state.camera_on) stopRecording();         // stopped while we were starting
  } catch (err) {
    recorder = null;
    toast("Could not start recording this session");
  } finally {
    recStarting = false;
  }
}

/** The REC timer on the video and in the History list. */
function updateTimer() {
  const text = mmss((performance.now() - recStartedAt) / 1000);
  $("#rec-timer-text").textContent = `REC ${text}`;
  $("#rec-live-time").textContent = text;
}

/** Stop recording and upload the video; the server saves it with its translations. */
function stopRecording() {
  const r = recorder, sid = recSessionId, chunks = recChunks;
  const type = recMime.split(";")[0];
  const seconds = (performance.now() - recStartedAt) / 1000;
  recorder = null;
  recSessionId = null;
  clearInterval(recTimer);
  $("#rec-timer-text").textContent = `Saving ${mmss(seconds)}…`;
  $("#rec-timer").classList.add("saving");
  savingNow = true;
  renderLiveRecording();

  saving = new Promise((resolve) => {
    const upload = async () => {
      try {
        r.stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunks, { type });
        const res = await fetch("/api/session/stop", {
          method: "POST", headers: { "Content-Type": type, "X-Session-Id": sid }, body: blob,
        });
        const data = await res.json().catch(() => ({}));
        toast(res.ok ? `Recording saved (${mmss(seconds)}). Find it in History.`
                     : (data.error || "The recording could not be saved"));
      } catch {
        toast("The recording could not be saved: the server is not reachable");
      } finally {
        savingNow = false;
        $("#rec-timer").hidden = true;
        $("#rec-timer").classList.remove("saving");
        await loadRecordings();
        resolve();
      }
    };
    if (r.state === "inactive") upload();          // already stopped (e.g. an encoder error)
    else { r.onstop = upload; r.stop(); }          // onstop comes after the last piece of data
  });
}

/** The "Recording…" card at the top of the History list, with the live text. */
function renderLiveRecording() {
  const live = $("#rec-live");
  live.hidden = !recorder;
  if (recorder) $("#rec-live-name").textContent = sessionName || "Recording";
  if (recorder && state) $("#rec-live-text").textContent = state.english || "Waiting for the first sign…";
}

/** Fetch the saved recordings and redraw the lists. */
async function loadRecordings() {
  try {
    const res = await fetch("/api/recordings", { cache: "no-store" });
    if (!res.ok) return;
    recordings = await res.json();
  } catch {
    return;
  }
  renderRecordings();
}

/** The name typed for a recording (older recordings have none). */
function recordingName(r) {
  return r.name || "Untitled translation";
}

/** One recording in a list: picture with length, name, date, text. Click = open the player. */
function recordingCard(r) {
  const thumb = r.thumb
    ? el("img", { src: `/recordings/${r.thumb}`, alt: "", loading: "lazy" })
    : el("span", { class: "rec-noimg" }, icon("video"));
  const count = r.items.length;
  return el("button", { class: "rec-item", type: "button", title: "Watch this recording",
                        onclick: () => openPlayer(r.id) },
    el("span", { class: "rec-thumb" }, thumb, el("span", { class: "rec-play" }, icon("play")),
       el("span", { class: "rec-dur" }, mmss(r.duration))),
    el("span", { class: "rec-info" },
       el("span", { class: "rec-name" }, recordingName(r)),
       el("span", { class: "rec-when" }, dateTime(r.started)),
       el("span", { class: "rec-count" }, count ? `${count} translation${count > 1 ? "s" : ""}` : "No signs translated"),
       r.english ? el("span", { class: "rec-en" }, r.english) : null,
       r.malayalam ? el("span", { class: "rec-ml", lang: "ml" }, r.malayalam) : null));
}

/** Redraw the History sidebar and the History page list (only when they changed). */
function renderRecordings() {
  const key = recordings.map((r) => r.id).join();
  if (key === recordingsKey) return;
  recordingsKey = key;
  const n = recordings.length;
  const label = n ? `${n} recording${n > 1 ? "s" : ""}` : "No recordings yet";
  $("#history-count").textContent = label;
  $("#recordings-count").textContent = label;
  const empty = () => el("p", { class: "empty" },
    "Press Start Camera to record a session. Stop Camera saves it here with its translations.");
  $("#history-side").replaceChildren(...(n ? recordings.map(recordingCard) : [empty()]));
  $("#recordings-full").replaceChildren(...(n ? recordings.map(recordingCard) : [empty()]));
}

// ---------------------------------------------------------------- the player
const player = $("#player");
const playerVideo = $("#player-video");

/** Open a saved recording: video, translations with times, full text. */
function openPlayer(id) {
  const r = recordings.find((x) => x.id === id);
  if (!r) return;
  playing = r;
  $("#player-title").textContent = recordingName(r);
  const n = r.items.length;
  $("#player-meta").textContent = `${dateTime(r.started)} · ${mmss(r.duration)} · ${r.mode === "spell" ? "Spelling" : "Sign words"} · `
    + (n ? `${n} translation${n > 1 ? "s" : ""}` : "no signs translated");
  $("#player-items").replaceChildren(...(n ? r.items.map((item, i) =>
    el("li", {},
       el("button", { type: "button", "data-index": i, onclick: () => seekTo(item.t) },
          el("span", { class: "t" }, mmss(item.t)),
          el("span", { class: "en" }, item.en),
          el("span", { class: "ml", lang: "ml" }, item.ml),
          item.demo ? el("span", { class: "tag tag-demo" }, "demo") : null)))
    : [el("li", { class: "empty" }, "No signs were translated in this recording.")]));
  $("#player-en").textContent = r.english || "—";
  $("#player-ml").textContent = r.malayalam || "—";
  const download = $("#player-download");
  download.href = `/recordings/${r.video}`;
  download.setAttribute("download", `signbridge-${r.video}`);
  fixingDuration = false;
  playerVideo.src = `/recordings/${r.video}`;
  updatePlayerCaption();
  player.showModal();
}

/** Jump the video to `t` seconds and play. */
function seekTo(t) {
  fixingDuration = false;
  playerVideo.currentTime = t;
  playerVideo.play().catch(() => {});
}

/** The subtitle under the video: the translations up to the current moment (last 7). */
function updatePlayerCaption() {
  if (!playing) return;
  const now = fixingDuration ? 0 : playerVideo.currentTime;
  const past = playing.items.filter((item) => item.t <= now + 0.05);
  const words = past.slice(-7).map((item) => (lang === "ml" ? item.ml : item.en)).filter(Boolean);
  const cap = $("#player-caption");
  cap.textContent = words.join(" ");
  cap.lang = lang;
  // highlight the latest translation in the list
  $$("#player-items button").forEach((b) =>
    b.classList.toggle("now", Number(b.dataset.index) === past.length - 1));
}

/**
 * Stop the video and let go of its file at once (Windows can't delete a file
 * that is still being read). Safe to call twice.
 */
function releaseVideo() {
  playerVideo.pause();
  playerVideo.removeAttribute("src");
  playerVideo.load();
  fixingDuration = false;
  playing = null;
}

/** Close the player (the button, Delete, or Esc via the "close" event). */
function closePlayer() {
  releaseVideo();
  if (player.open) player.close();
}

player.addEventListener("close", releaseVideo);   // Esc closes the dialog by itself

// Videos recorded by browsers often don't store their length, so the player
// shows no total time and can't seek. Jumping far past the end once makes the
// browser find the real length; then we jump back to the start.
playerVideo.addEventListener("loadedmetadata", () => {
  if (!Number.isFinite(playerVideo.duration)) {
    fixingDuration = true;
    playerVideo.currentTime = 1e101;
  }
});
playerVideo.addEventListener("seeked", () => {
  if (fixingDuration) {
    fixingDuration = false;
    playerVideo.currentTime = 0;
  }
  updatePlayerCaption();
});
playerVideo.addEventListener("timeupdate", updatePlayerCaption);

/** Delete the open recording after asking. */
async function deletePlaying() {
  if (!playing) return;
  const r = playing;
  if (!confirm(`Delete "${recordingName(r)}" (${dateTime(r.started)})? This can't be undone.`)) return;
  closePlayer();                                   // stop reading the file first
  const data = await action("recordings/delete", { id: r.id });
  if (data && data.ok) toast("Recording deleted");
  await loadRecordings();
}

// ---------------------------------------------------------------- naming a new translation
const nameDialog = $("#name-dialog");
let nameResolve = null;        // finishes askName()'s Promise

/**
 * Ask for the name of the new translation.
 * Returns a Promise: the cleaned name, or null if the user cancelled.
 */
function askName() {
  if (nameDialog.open) return Promise.resolve(null);
  const input = $("#session-name");
  input.value = `Translation ${recordings.length + 1}`;
  $("#name-error").hidden = true;
  nameDialog.showModal();
  input.focus();
  input.select();
  return new Promise((resolve) => { nameResolve = resolve; });
}

/** Close the name dialog with `value` (a name, or null = cancelled). */
function finishName(value) {
  const resolve = nameResolve;
  nameResolve = null;
  if (nameDialog.open) nameDialog.close();
  if (resolve) resolve(value);
}

$("#name-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const name = $("#session-name").value.replace(/\s+/g, " ").trim();
  if (!name) {
    $("#name-error").textContent = "Please enter a name.";
    $("#name-error").hidden = false;
    return;
  }
  finishName(name);
});
$("#name-cancel").addEventListener("click", () => finishName(null));
nameDialog.addEventListener("close", () => finishName(null));   // Esc

/**
 * Start Camera / Start Translation: ask for a name, then start a NEW
 * translation (camera on if needed, empty text, recording with timer).
 */
async function startNamedTranslation() {
  if (recorder || recStarting || wantRecording) return;   // one is already starting / running
  const name = await askName();
  if (!name) return;                                       // cancelled: nothing starts
  pendingName = name;
  wantRecording = true;                // begins on the next camera frame (drawForRecording)
  if (!state || !state.camera_on) {
    const data = await action("camera/start");
    if (!data || !data.ok) wantRecording = false;   // server not reachable: nothing started
  }
}

// ------------------------------------------------------------------ Spell mode
/**
 * The spell bar at the bottom of the video: finished words, the word being
 * spelled (highlighted), and the letter being held with a progress bar that
 * fills up until the letter is added.
 */
function renderSpell(s) {
  const spelling = s.mode === "spell";
  $$("[data-spell-only]").forEach((n) => { n.hidden = !spelling; });
  $$("[data-mode-switch] button").forEach((b) => b.classList.toggle("active", b.dataset.mode === s.mode));
  // English / Malayalam letters: only offered when both letter models are trained
  const langs = s.letter_languages || [];
  $$("[data-letters-switch]").forEach((n) => { n.hidden = !spelling || langs.length < 2; });
  $$("[data-letters-switch] button").forEach((b) =>
    b.classList.toggle("active", b.dataset.letters === s.letters_language));
  const malayalam = spelling && s.letters_language === "malayalam";
  // "Simulate a sign" adds sample WORDS-mode signs, so it has no place in Spell mode
  $$('[data-action="simulate"]').forEach((b) => { b.hidden = !s.demo || spelling; });
  $("#demo-text").textContent = spelling
    ? "No letters model is loaded, so spelling is off. Train it with src/train_letters.py and restart the server."
    : "No sign recognition model is connected. Sentences below are sample data, not real recognition of your gestures.";
  renderSpellDebug(s.spell_debug);
  const show = spelling && s.camera_on;
  stage.classList.toggle("spelling", show);
  $("#spell-bar").hidden = !show;
  if (!show) return;

  const sp = s.spell;
  const done = sp.words.join(" ");
  $("#spell-done").textContent = done + (done && sp.current ? " " : "");
  $("#spell-cur").textContent = sp.current;
  $("#spell-bar").lang = malayalam ? "ml" : "en";
  const chip = $("#spell-letter");
  chip.hidden = !(sp.holding && sp.letter);
  chip.classList.toggle("added", sp.progress >= 1);
  // Malayalam: the letter as written plus its name, e.g. "ക Ka"
  $("#spell-letter-text").textContent =
    malayalam && sp.symbol ? `${sp.symbol} ${sp.letter}` : (sp.letter || "");
  $("#spell-progress-fill").style.width = `${Math.round(sp.progress * 100)}%`;
}

/**
 * Debug line under the spell buttons: the 3 most likely letters and which
 * hand slots are filled, to see why a letter (e.g. C, P, Q) is not recognised.
 */
function renderSpellDebug(d) {
  if (!d) return;
  const top = d.top.length
    ? d.top.map((t) => `${t.letter} ${Math.round(t.p * 100)}%`).join(" · ")
    : "no hand";
  const slot = (on) => (on ? "yes" : "no");
  $("#spell-debug").textContent =
    `Model sees: ${top}  |  hand slot 1 (Left): ${slot(d.slots[0])}, slot 2 (Right): ${slot(d.slots[1])}`;
}

// ------------------------------------------------------------------ Record page
let recSignsKey = "";        // to rebuild the sign list only when the counts change

/** The name shown for a sign (the idle class has no English text). */
function signName(sample) {
  return sample.en || "nothing (no sign)";
}

/** Redraw the Record page: sign list, overlay on the video, buttons, table. */
function renderRecord() {
  const s = state;
  const rec = s.recording;
  const target = s.sample_target;

  // sign drop-down (keeps the current choice)
  const select = $("#rec-sign");
  const letters = s.letter_samples || [];
  const key = JSON.stringify([s.samples, letters, s.ml_letter_samples]);
  if (key !== recSignsKey) {
    recSignsKey = key;
    const chosen = select.value;
    const option = (x) => el("option", { value: x.label }, `${signName(x)} — ${x.own} recorded`);
    const groups = [el("optgroup", { label: "Words (for train.py)" }, ...s.samples.map(option))];
    // Letters of the fingerspelling model: your own hands, for train_letters.py
    if (letters.length) {
      groups.push(el("optgroup", { label: "Letters (for train_letters.py)" }, ...letters.map(option)));
    }
    // Malayalam letters: for train_letters.py --language malayalam
    const mlLetters = s.ml_letter_samples || [];
    if (mlLetters.length) {
      const mlOption = (x) => el("option", { value: x.label }, `${x.en} ${x.ml} — ${x.own} recorded`);
      groups.push(el("optgroup", { label: "Malayalam letters (for train_letters.py --language malayalam)" },
                     ...mlLetters.map(mlOption)));
    }
    select.replaceChildren(...groups);
    if (chosen) select.value = chosen;
    renderRecordTable();
  }

  // overlay over the video
  const overlay = $("#rec-overlay");
  overlay.hidden = !rec;
  if (rec) {
    const counting = rec.phase === "countdown";
    overlay.classList.toggle("is-rec", !counting);
    $("#rec-title").textContent = counting
      ? `Get ready: ${signName(rec).toUpperCase()}`
      : `● REC  ${signName(rec).toUpperCase()}`;
    $("#rec-ml").textContent = rec.ml;
    $("#rec-big").textContent = counting
      ? String(Math.max(1, Math.ceil(rec.seconds_left)))
      : `${rec.frames}/${rec.seq_len}`;
    $("#rec-bar-fill").style.width = counting ? "0%" : `${(100 * rec.frames) / rec.seq_len}%`;
    $("#rec-sub").textContent = `Sample ${rec.done + 1} of ${rec.target}`;
    select.value = rec.sign;
  }

  // hands pill
  const hands = s.camera_on ? s.hands : null;
  setPill($("#rec-hands-pill"), hands === null ? "off" : hands === 0 ? "warn" : "good",
          hands === null ? "Camera off" : hands === 0 ? "No hands" : `${hands} hand${hands > 1 ? "s" : ""}`);

  // buttons + message
  $("#rec-start").disabled = !!rec;
  $("#rec-stop").disabled = !rec;
  $("#rec-undo").disabled = !s.can_undo;
  select.disabled = !!rec;
  $("#rec-count").disabled = !!rec;
  $("#rec-message").textContent = s.record_message;
  $("#rec-message").classList.toggle("bad", s.record_message.startsWith("Not saved"));

  const total = s.samples.reduce((n, x) => n + x.own + x.imported, 0);
  const ready = s.samples.filter((x) => x.own + x.imported >= target).length;
  $("#rec-total").textContent = `${total} samples · ${ready} of ${s.samples.length} signs have ${target}+`;
}

/** The table of samples per sign, with a progress bar towards the target. */
function renderRecordTable() {
  const target = state.sample_target;
  const head = el("div", { class: "rec-row rec-head" },
    el("span", {}, "Sign"), el("span", {}, "Malayalam"), el("span", {}, "Recorded"),
    el("span", {}, "Imported"), el("span", {}, `Progress to ${target}`));
  const rows = state.samples.map((x) => {
    const n = x.own + x.imported;
    const pct = Math.min(100, (100 * n) / target);
    const bar = el("span", { class: "rec-progress" }, el("span", { style: `width:${pct}%` }));
    return el("div", { class: `rec-row${n >= target ? " done" : ""}` },
      el("strong", {}, signName(x)), el("span", { lang: "ml" }, x.ml || "—"),
      el("span", {}, String(x.own)), el("span", {}, String(x.imported)), bar);
  });
  $("#rec-table").replaceChildren(head, ...rows);
}

/** One history entry as a card. `wide` = the layout of the History page. */
function historyItem(h, wide) {
  const copyBtn = el("button", { class: "mini-copy", onclick: () => copyText(`${h.en}\n${h.ml}`) },
                     icon("copy"), "Copy");
  const tag = h.demo ? el("span", { class: "tag tag-demo" }, "demo")
                     : el("span", { class: "tag tag-conf" }, `${Math.round(h.confidence * 100)}%`);
  const top = el("div", { class: wide ? "h-meta" : "h-top" }, icon("clock"), clock(h.time),
                 el("span", { class: "grow" }), tag, copyBtn);
  const en = el("div", { class: "h-line" }, flag("gb"), h.en);
  const ml = el("div", { class: "h-line ml-line" }, flag("in"), el("span", { lang: "ml" }, h.ml));
  return wide ? el("div", { class: "h-item" }, en, ml, top) : el("div", { class: "h-item" }, top, en, ml);
}

/** Redraw both history lists (sidebar and History page), newest first. */
function renderHistory() {
  const query = $("#history-search").value.trim().toLowerCase();
  const key = JSON.stringify(state.history) + query;
  if (key === historyKey) return;
  historyKey = key;

  const items = [...state.history].reverse();
  const n = items.length;
  const shown = items.filter((h) => !query || h.en.toLowerCase().includes(query) || h.ml.includes(query));
  const full = $("#history-full");
  full.replaceChildren(...(shown.length ? shown.map((h) => historyItem(h, true))
                       : [el("p", { class: "empty" }, n ? "No matches." : "No signs translated in this session yet.")]));
}

// ------------------------------------------------------------------ helpers
/** Show a short message at the bottom of the screen. */
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.remove("show"), 1800);
}

/** Copy text to the clipboard (works on localhost). */
async function copyText(text) {
  if (!text) return toast("Nothing to copy yet");
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = el("textarea", {}, text);          // older-browser fallback
    document.body.append(ta); ta.select(); document.execCommand("copy"); ta.remove();
  }
  toast("Copied");
}

/** The whole history as plain text, oldest first. */
function historyText() {
  return state.history.map((h) => `${clock(h.time)}\t${h.en}\t${h.ml}${h.demo ? "\t(demo)" : ""}`).join("\n");
}

// ------------------------------------------------------------------ full screen
const stage = $("#stage");

function enterFull() {
  stage.classList.add("full");
  if (stage.requestFullscreen) stage.requestFullscreen().catch(() => {});
}

function exitFull() {
  stage.classList.remove("full");
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
}

document.addEventListener("fullscreenchange", () => {
  if (!document.fullscreenElement) stage.classList.remove("full");   // Esc pressed
});

// ------------------------------------------------------------------ pages (#home, #translator, ...)
const ROUTES = ["home", "translator", "record", "history", "about"];

function route() {
  const name = ROUTES.includes(location.hash.slice(1)) ? location.hash.slice(1) : "home";
  $$("[data-page]").forEach((p) => { p.hidden = p.dataset.page !== name; });
  $$("[data-route]").forEach((a) => a.classList.toggle("active", a.dataset.route === name));
  if (name !== "translator" && stage.classList.contains("full")) exitFull();
  window.scrollTo(0, 0);
}

// ------------------------------------------------------------------ wiring up the buttons
function setup() {
  renderIcons();

  // every button with data-action="..." sends that action to the server
  $$("[data-action]").forEach((b) => b.addEventListener("click", () => action(b.dataset.action)));

  // Start Camera on the Translator page = start a new, named translation
  $("#start-camera").addEventListener("click", startNamedTranslation);
  $$("[data-camera-start]").forEach((b) => b.addEventListener("click", () => action("camera/start")));
  $$("[data-camera-stop]").forEach((b) => b.addEventListener("click", () => action("camera/stop")));

  // Record page
  $("#rec-start").addEventListener("click", () => {
    const count = Number($("#rec-count").value);
    if (!Number.isInteger(count) || count < 1 || count > 200) return toast("Samples: a number from 1 to 200");
    action("record/start", { sign: $("#rec-sign").value, count });
  });
  $("#rec-stop").addEventListener("click", () => action("record/stop"));
  $("#rec-undo").addEventListener("click", () => action("record/undo"));
  $("#stop-camera").addEventListener("click", () => action("camera/stop"));
  // Stop Translation saves the translation; Start Translation asks for a new name
  $("#toggle-translate").addEventListener("click", () =>
    (state && state.translating ? action("translate/stop") : startNamedTranslation()));
  $("#tb-camera").addEventListener("click", () =>
    (state && state.camera_on ? action("camera/stop") : startNamedTranslation()));
  $("#tb-translate").addEventListener("click", () =>
    (state && state.translating ? action("translate/stop") : startNamedTranslation()));

  $$("[data-lang-switch] button").forEach((b) => b.addEventListener("click", () => {
    lang = b.dataset.lang;                          // display only: the camera keeps running
    localStorage.setItem("signbridge-lang", lang);
    render();
    updatePlayerCaption();
  }));

  $$("[data-copy]").forEach((b) => b.addEventListener("click", () => copyText(sentence())));
  $("#copy-all").addEventListener("click", () => copyText(state ? historyText() : ""));
  $("#download").addEventListener("click", () => {
    if (!state || !state.history.length) return toast("History is empty");
    const blob = new Blob([historyText() + "\n"], { type: "text/plain;charset=utf-8" });
    const a = el("a", { href: URL.createObjectURL(blob), download: "signbridge-history.txt" });
    a.click();
    URL.revokeObjectURL(a.href);
  });
  $("#history-search").addEventListener("input", () => state && renderHistory());

  $("#fullscreen-btn").addEventListener("click", enterFull);

  // recording player
  $("#player-close").addEventListener("click", closePlayer);
  $("#player-copy").addEventListener("click", () =>
    playing && copyText(`${playing.english}\n${playing.malayalam}`));
  $("#player-delete").addEventListener("click", deletePlaying);
  // closing the page while recording would lose the video: ask first
  window.addEventListener("beforeunload", (e) => {
    if (recorder || savingNow) { e.preventDefault(); e.returnValue = ""; }
  });
  $("#tb-exit").addEventListener("click", exitFull);

  // Spell / Words mode switch
  $$("[data-mode-switch] button").forEach((b) => b.addEventListener("click", () =>
    action("mode", { mode: b.dataset.mode })));
  // English / Malayalam letters in Spell mode
  $$("[data-letters-switch] button").forEach((b) => b.addEventListener("click", () =>
    action("letters", { language: b.dataset.letters })));

  // Home page: "Press any key to continue"
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && stage.classList.contains("full")) return exitFull();
    if (player.open || nameDialog.open) return;     // keys belong to the open dialog
    // Translator page in Spell mode: Space ends the word, Backspace deletes a letter
    const onTranslator = !$('[data-page="translator"]').hidden;
    const typing = ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName);
    const modifier = e.ctrlKey || e.altKey || e.metaKey;
    if (onTranslator && !typing && !modifier && state && state.mode === "spell" &&
        (e.key === " " || e.key === "Backspace")) {
      // A clicked button keeps the focus, and Space would press it AGAIN
      // (e.g. Clear). preventDefault + blur stop that; the key does its job instead.
      e.preventDefault();
      if (e.target.tagName === "BUTTON") e.target.blur();
      return action(e.key === " " ? "spell/space" : "spell/backspace");
    }
    const onHome = !$('[data-page="home"]').hidden;
    if (onHome && !e.ctrlKey && !e.altKey && !e.metaKey && e.key !== "Tab") location.hash = "#translator";
  });

  // vocabulary for the About page
  fetch("/api/signs").then((r) => r.json()).then((signs) => {
    $("#vocab").replaceChildren(...signs.map((s) =>
      el("div", {}, el("strong", {}, s.en), el("span", { lang: "ml" }, s.ml))));
  }).catch(() => {});

  window.addEventListener("hashchange", route);
  route();
  loadRecordings();
  pollLoop();
}

setup();
