/**
 * dashboard.js — DrowsAI Frontend Logic (fixed)
 *
 * Key fixes vs previous version:
 *  1. Video feed is connected ONLY after backend reports status="active"
 *     (model can take 10-15s to load — connecting src too early causes
 *     the <img> to error out and never show the stream)
 *  2. Loading spinner shown during "initialising" phase
 *  3. Stop button flow fixed — no race between stopPolling and isRunning
 *  4. btnStart innerHTML preserved correctly after async op
 *  5. Backend path mismatch: model path now resolved from BACKEND_DIR
 */
"use strict";

/* ── Constants ─────────────────────────────────────────────────────────── */
const POLL_MS        = 500;    // poll every 500ms (relaxed to reduce flood)
const GAUGE_ARC      = 257.5;  // SVG stroke-dasharray length
const SCORE_MAX_DEF  = 30;

/* ── Element cache ─────────────────────────────────────────────────────── */
const g = id => document.getElementById(id);
const el = {
  statusPill:    g("statusPill"),
  statusDot:     g("statusDot"),
  statusText:    g("statusText"),
  sessionClock:  g("sessionClock"),

  cameraIdle:    g("cameraIdle"),
  cameraStream:  g("cameraStream"),
  alertOverlay:  g("alertOverlay"),
  loadingMsg:    g("loadingMsg"),      // new spinner element

  faceCount:     g("faceCount"),
  eyeLeft:       g("eyeLeft"),
  eyeRight:      g("eyeRight"),
  fpsBadge:      g("fpsBadge"),
  badgeLeftEye:  g("badgeLeftEye"),
  badgeRightEye: g("badgeRightEye"),

  btnStart:      g("btnStart"),
  btnStop:       g("btnStop"),

  gaugeFill:     g("gaugeFill"),
  gaugeNumber:   g("gaugeNumber"),
  gaugeState:    g("gaugeState"),

  statAlerts:    g("statAlerts"),
  statDuration:  g("statDuration"),
  statScore:     g("statScore"),
  statFaces:     g("statFaces"),

  scoreLabel:    g("scoreLabel"),
  scorebarFill:  g("scorebarFill"),

  logList:       g("logList"),
  errorToast:    g("errorToast"),
  toastMsg:      g("toastMsg"),
};

/* ── Internal state ────────────────────────────────────────────────────── */
let pollTimer      = null;
let clockTimer     = null;
let clockStart     = null;
let lastLogLen     = 0;
let videoConnected = false;   // true once src="/video_feed" has been set
let appRunning     = false;   // mirrors backend running state

/* ══════════════════════════════════════════════════════════════════════════
   GAUGE
══════════════════════════════════════════════════════════════════════════ */
function setGauge(score, scoreMax, isAlert) {
  const pct      = Math.min(1, Math.max(0, score / (scoreMax || SCORE_MAX_DEF)));
  const alertPct = 1 - pct;
  const offset   = GAUGE_ARC * pct;

  el.gaugeFill.style.strokeDashoffset = offset;

  const colour = pct < 0.4 ? "var(--cyan)"
               : pct < 0.65 ? "var(--amber)"
               : "var(--red)";
  el.gaugeFill.style.stroke  = colour;
  el.gaugeNumber.textContent = Math.round(alertPct * 100);
  el.gaugeNumber.style.fill  = colour;

  if (!appRunning) {
    el.gaugeState.textContent  = "IDLE";
    el.gaugeState.className    = "gauge-state";
    el.gaugeState.style.color  = "";
  } else if (isAlert) {
    el.gaugeState.textContent  = "DROWSY!";
    el.gaugeState.className    = "gauge-state alert";
    el.gaugeState.style.color  = "";
  } else if (pct > 0.4) {
    el.gaugeState.textContent  = "WARNING";
    el.gaugeState.className    = "gauge-state";
    el.gaugeState.style.color  = "var(--amber)";
  } else {
    el.gaugeState.textContent  = "ALERT";
    el.gaugeState.className    = "gauge-state active";
    el.gaugeState.style.color  = "";
  }
}

/* ══════════════════════════════════════════════════════════════════════════
   SESSION CLOCK
══════════════════════════════════════════════════════════════════════════ */
function startClock() {
  clockStart = new Date();
  if (clockTimer) clearInterval(clockTimer);
  clockTimer = setInterval(() => {
    const s   = Math.floor((new Date() - clockStart) / 1000);
    const hh  = Math.floor(s / 3600);
    const mm  = String(Math.floor((s % 3600) / 60)).padStart(2, "0");
    const ss  = String(s % 60).padStart(2, "0");
    el.sessionClock.textContent = `${hh}:${mm}:${ss}`;
  }, 1000);
}

function stopClock() {
  if (clockTimer) { clearInterval(clockTimer); clockTimer = null; }
  el.sessionClock.textContent = "—:——:——";
}

/* ══════════════════════════════════════════════════════════════════════════
   STATUS PILL
══════════════════════════════════════════════════════════════════════════ */
const STATUS_LABEL = {
  idle:         "System Idle",
  initialising: "Loading model…",
  active:       "Monitoring Active",
  alert:        "⚠  Drowsiness Detected!",
  error:        "Error",
};

function setStatusPill(status) {
  el.statusText.textContent = STATUS_LABEL[status] || status;
  el.statusPill.className   = `status-pill ${status}`;
  el.statusDot.className    = `status-dot ${status}`;
}

/* ══════════════════════════════════════════════════════════════════════════
   VIDEO FEED  — connected lazily after backend is truly active
══════════════════════════════════════════════════════════════════════════ */
function connectVideoFeed() {
  if (videoConnected) return;
  videoConnected = true;

  // Hide the loading message, show the stream
  if (el.loadingMsg) el.loadingMsg.classList.add("hidden");
  el.cameraStream.classList.remove("hidden");

  // Add a cache-buster so the browser always opens a fresh connection
  el.cameraStream.src = `/video_feed?t=${Date.now()}`;

  // If the stream errors (camera dropped etc.), show an error
  el.cameraStream.onerror = () => {
    el.cameraStream.classList.add("hidden");
    showError("Video stream disconnected. Try stopping and starting again.");
  };
}

/* ══════════════════════════════════════════════════════════════════════════
   LOG
══════════════════════════════════════════════════════════════════════════ */
function renderLog(entries) {
  if (!entries || entries.length === lastLogLen) return;
  lastLogLen = entries.length;
  el.logList.innerHTML = "";
  if (!entries.length) {
    el.logList.innerHTML = '<li class="log-entry log-idle">No events yet.</li>';
    return;
  }
  for (const e of entries) {
    const li  = document.createElement("li");
    const isA = e.msg.includes("⚠") || e.msg.toLowerCase().includes("alert");
    const isO = e.msg.startsWith("✓");
    li.className = `log-entry ${isA ? "log-alert" : isO ? "log-ok" : ""}`;
    li.innerHTML = `<time>${e.time}</time><span>${e.msg}</span>`;
    el.logList.appendChild(li);
  }
}

/* ══════════════════════════════════════════════════════════════════════════
   EYE BADGES
══════════════════════════════════════════════════════════════════════════ */
function setEyeBadge(badgeEl, valEl, label) {
  if (label === "Open") {
    badgeEl.className  = "badge eye-open";
    valEl.textContent  = "Open";
    valEl.style.color  = "var(--cyan)";
  } else if (label === "Closed") {
    badgeEl.className  = "badge eye-closed";
    valEl.textContent  = "Closed";
    valEl.style.color  = "var(--red)";
  } else {
    badgeEl.className  = "badge";
    valEl.textContent  = "—";
    valEl.style.color  = "";
  }
}

function fmtDur(sec) {
  return `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;
}

/* ══════════════════════════════════════════════════════════════════════════
   MAIN STATUS HANDLER  (called every poll tick)
══════════════════════════════════════════════════════════════════════════ */
function applyStatus(data) {
  const {
    status, alert: isAlert,
    drowsiness_score, score_max,
    fps, eye_states, faces_detected,
    alert_count, session_duration,
    log, error
  } = data;

  setStatusPill(status);

  /* ── Error state ─────────────────────────────────────────────────────── */
  if (status === "error") {
    showError(error || "An unknown error occurred.");
    _resetToIdle();
    return;
  }

  /* ── Initialising — model still loading ─────────────────────────────── */
  if (status === "initialising") {
    // Keep showing the loading message, don't connect video yet
    if (el.loadingMsg) {
      el.loadingMsg.classList.remove("hidden");
      el.loadingMsg.textContent = "⏳  Loading model — please wait…";
    }
    return;
  }

  /* ── Active / Alert — connect video feed on first active tick ────────── */
  if (status === "active" || status === "alert") {
    connectVideoFeed();
  }

  /* ── Gauge ───────────────────────────────────────────────────────────── */
  setGauge(drowsiness_score, score_max, isAlert);

  /* ── Scorebar ─────────────────────────────────────────────────────────── */
  const pct = Math.min(100, ((drowsiness_score || 0) / (score_max || 30)) * 100);
  el.scorebarFill.style.width = pct + "%";
  isAlert ? el.scorebarFill.classList.add("alert")
          : el.scorebarFill.classList.remove("alert");
  el.scoreLabel.textContent = `${drowsiness_score || 0} / ${score_max || 30}`;

  /* ── Alert overlay ───────────────────────────────────────────────────── */
  isAlert ? el.alertOverlay.classList.remove("hidden")
          : el.alertOverlay.classList.add("hidden");

  /* ── Badges ──────────────────────────────────────────────────────────── */
  el.faceCount.textContent = faces_detected || 0;
  el.fpsBadge.textContent  = fps || 0;
  const eyes = eye_states || [];
  setEyeBadge(el.badgeLeftEye,  el.eyeLeft,  eyes[0] || null);
  setEyeBadge(el.badgeRightEye, el.eyeRight, eyes[1] || null);

  /* ── Stats ───────────────────────────────────────────────────────────── */
  el.statAlerts.textContent   = alert_count    || 0;
  el.statDuration.textContent = fmtDur(session_duration || 0);
  el.statScore.textContent    = drowsiness_score || 0;
  el.statFaces.textContent    = faces_detected   || 0;

  /* ── Log ─────────────────────────────────────────────────────────────── */
  renderLog(log);
}

/* ══════════════════════════════════════════════════════════════════════════
   POLLING
══════════════════════════════════════════════════════════════════════════ */
function startPolling() {
  if (pollTimer) return;
  pollTimer = setInterval(async () => {
    try {
      const r = await fetch("/api/status");
      applyStatus(await r.json());
    } catch (_) { /* network blip — ignore */ }
  }, POLL_MS);
}

function stopPolling() {
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
}

/* ══════════════════════════════════════════════════════════════════════════
   UI STATE HELPERS
══════════════════════════════════════════════════════════════════════════ */
function _resetToIdle() {
  stopPolling();
  stopClock();
  appRunning     = false;
  videoConnected = false;
  lastLogLen     = 0;

  // Hide stream, show idle placeholder
  el.cameraStream.src = "";
  el.cameraStream.classList.add("hidden");
  el.cameraIdle.classList.remove("hidden");
  if (el.loadingMsg) el.loadingMsg.classList.add("hidden");
  el.alertOverlay.classList.add("hidden");

  // Buttons
  el.btnStop.classList.add("hidden");
  el.btnStart.classList.remove("hidden");
  el.btnStart.disabled = false;
  el.btnStart.innerHTML = _startBtnHTML();

  // Reset instruments
  setStatusPill("idle");
  setGauge(0, 30, false);
  el.scorebarFill.style.width   = "0%";
  el.scoreLabel.textContent     = "0 / 30";
  el.gaugeNumber.textContent    = "100";
}

function _startBtnHTML() {
  return `<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor">
    <polygon points="3,2 14,8 3,14"/>
  </svg> Start Monitoring`;
}

/* ══════════════════════════════════════════════════════════════════════════
   ERROR TOAST
══════════════════════════════════════════════════════════════════════════ */
function showError(msg) {
  el.toastMsg.textContent = msg;
  el.errorToast.classList.remove("hidden");
  // Auto-hide after 8 seconds
  setTimeout(() => el.errorToast.classList.add("hidden"), 8000);
}

/* ══════════════════════════════════════════════════════════════════════════
   PUBLIC: START
══════════════════════════════════════════════════════════════════════════ */
window.startMonitoring = async function () {
  // Guard: prevent double-click
  if (appRunning) return;

  el.btnStart.disabled     = true;
  el.btnStart.textContent  = "Starting…";

  try {
    const res  = await fetch("/api/start", { method: "POST" });
    const data = await res.json();

    if (!data.ok) {
      showError(data.error || "Failed to start detection.");
      el.btnStart.disabled   = false;
      el.btnStart.innerHTML  = _startBtnHTML();
      return;
    }
  } catch (e) {
    showError("Cannot reach Flask server. Is app.py running?");
    el.btnStart.disabled  = false;
    el.btnStart.innerHTML = _startBtnHTML();
    return;
  }

  // Backend accepted the start — update UI
  appRunning     = true;
  videoConnected = false;
  lastLogLen     = 0;

  // Show loading state (model takes ~15s to load)
  el.cameraIdle.classList.add("hidden");
  if (el.loadingMsg) {
    el.loadingMsg.classList.remove("hidden");
    el.loadingMsg.textContent = "⏳  Loading model — please wait…";
  }

  // Show Stop button
  el.btnStart.classList.add("hidden");
  el.btnStop.classList.remove("hidden");

  el.logList.innerHTML = '<li class="log-entry log-idle">Starting detection…</li>';

  startPolling();
  startClock();
};

/* ══════════════════════════════════════════════════════════════════════════
   PUBLIC: STOP
══════════════════════════════════════════════════════════════════════════ */
window.stopMonitoring = async function () {
  // Immediately reset UI — don't wait for server
  _resetToIdle();

  // Tell the server to stop (best-effort)
  try { await fetch("/api/stop", { method: "POST" }); } catch (_) {}
};

/* ══════════════════════════════════════════════════════════════════════════
   BOOT
══════════════════════════════════════════════════════════════════════════ */
setGauge(0, 30, false);
