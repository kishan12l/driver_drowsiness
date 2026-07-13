"""
app.py  —  Flask bridge server for the Driver Drowsiness Detection frontend.
Connects the existing backend to the web dashboard without modifying any backend files.

Run:
    cd drowsiness_frontend
    python app.py
Open http://localhost:5000 in your browser.
"""

import sys
import os
import time
import threading
from pathlib import Path
from datetime import datetime

# ═══════════════════════════════════════════════════════════════════════════════
#  PATH RESOLUTION
#  ─────────────────────────────────────────────────────────────────────────────
#  We search for the .h5 model file directly — that anchors everything else.
#  This works for ALL layouts:
#
#   Layout A (recommended):          Layout B (flat — your current setup):
#   Driver/                          Driver/
#   ├── drowsiness_detection/        ├── detect_drowsiness.py
#   │   ├── detect_drowsiness.py     ├── model/
#   │   ├── model/                   │   └── drowsiness_model.h5
#   │   │   └── drowsiness_model.h5  ├── alarm/
#   │   └── alarm/                   │   └── alarm.wav
#   └── drowsiness_frontend/         └── drowsiness_frontend/
#       └── app.py                       └── app.py
# ═══════════════════════════════════════════════════════════════════════════════

def _resolve_paths():
    """
    Searches every likely root for a model/ folder containing a .h5 file,
    then derives backend_dir and alarm path from that confirmed location.
    Returns (backend_dir, model_file, alarm_file) as Path objects.
    """
    here       = Path(__file__).resolve().parent   # .../drowsiness_frontend/
    project    = here.parent                        # .../Driver/
    cwd        = Path.cwd().resolve()

    # Every directory that might contain a model/ subfolder
    candidates = []
    for root in [here, project, cwd, cwd.parent]:
        candidates.append(root)                              # flat: root/model/
        candidates.append(root / "drowsiness_detection")    # nested: root/drowsiness_detection/model/

    # Remove duplicates while preserving order
    seen = set()
    unique = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique.append(c)

    MODEL_NAMES = [
        "drowsiness_model.h5",           # ← your actual file
        "eye_state_cnn_model.h5",
        "eye_state_cnn_model_final.h5",
        "drowsiness_cnn_rnn_model.h5",
    ]

    print("[INFO] Searching for model file in:")
    for base in unique:
        model_dir = base / "model"
        # First look for known filenames
        for name in MODEL_NAMES:
            f = model_dir / name
            print(f"       Checking: {f}  →  {'FOUND ✓' if f.exists() else 'not found'}")
            if f.exists():
                alarm = base / "alarm" / "alarm.wav"
                return base, f, alarm
        # Then accept any .h5 in that model/ dir
        if model_dir.is_dir():
            h5s = list(model_dir.glob("*.h5"))
            if h5s:
                f = h5s[0]
                print(f"       Found via glob: {f}  ✓")
                alarm = base / "alarm" / "alarm.wav"
                return base, f, alarm

    # Nothing found — return best-guess paths so the error message is clear
    fallback_base  = project / "drowsiness_detection"
    if not fallback_base.exists():
        fallback_base = project
    fallback_model = fallback_base / "model" / "drowsiness_model.h5"
    fallback_alarm = fallback_base / "alarm" / "alarm.wav"
    return fallback_base, fallback_model, fallback_alarm


BACKEND_DIR, MODEL_FILE, ALARM_FILE = _resolve_paths()

print(f"\n[INFO] ── Path resolution result ──")
print(f"[INFO] Backend dir  : {BACKEND_DIR}")
print(f"[INFO] Model file   : {MODEL_FILE}")
print(f"[INFO] Model exists : {MODEL_FILE.exists()}")
print(f"[INFO] Alarm file   : {ALARM_FILE}")
print(f"[INFO] Alarm exists : {ALARM_FILE.exists()}\n")

# Add backend dir to Python path so detect_drowsiness can be imported
sys.path.insert(0, str(BACKEND_DIR))

# ── Flask + OpenCV ─────────────────────────────────────────────────────────────
from flask import Flask, Response, jsonify, render_template
import cv2
import numpy as np

app = Flask(__name__, template_folder="templates", static_folder="static")

# ── Shared state ───────────────────────────────────────────────────────────────
state = {
    "running":          False,
    "status":           "idle",
    "error":            None,
    "drowsiness_score": 0,
    "score_max":        30,
    "fps":              0.0,
    "eye_states":       [],
    "faces_detected":   0,
    "alert_count":      0,
    "session_start":    None,
    "session_duration": 0,
    "alert":            False,
    "log":              [],
    "model_loaded":     False,
    "model_path":       str(MODEL_FILE),
}
state_lock   = threading.Lock()
latest_frame = None
frame_lock   = threading.Lock()
_stop_event  = threading.Event()
_thread      = None


# ── Helpers ────────────────────────────────────────────────────────────────────
def _now():
    return datetime.now().strftime("%H:%M:%S")

def _log(msg: str):
    with state_lock:
        state["log"].insert(0, {"time": _now(), "msg": msg})
        state["log"] = state["log"][:50]
    print(f"[{_now()}] {msg}")

def _set_error(msg: str):
    with state_lock:
        state["status"]  = "error"
        state["error"]   = msg
        state["running"] = False
    _log(f"✗ {msg}")

def _make_error_frame(line1: str, line2: str = "") -> bytes:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:] = (18, 20, 28)
    cv2.rectangle(img, (8, 8), (631, 471), (60, 40, 220), 2)
    cv2.putText(img, "!", (296, 190),
                cv2.FONT_HERSHEY_SIMPLEX, 3.5, (60, 80, 255), 6)
    # Wrap line1 at 42 chars
    words, line, y = line1.split(), "", 270
    for w in words:
        if len(line) + len(w) + 1 > 42:
            cv2.putText(img, line.strip(), (30, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (160, 180, 255), 1)
            y += 28; line = ""
        line += w + " "
    if line.strip():
        cv2.putText(img, line.strip(), (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (160, 180, 255), 1)
    if line2:
        cv2.putText(img, line2, (30, y + 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (100, 100, 140), 1)
    _, jpg = cv2.imencode(".jpg", img)
    return jpg.tobytes()

def _push_frame(frame_bgr):
    _, jpg = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
    with frame_lock:
        global latest_frame
        latest_frame = jpg.tobytes()

def _preflight():
    if not MODEL_FILE.exists():
        return (f"Model not found: {MODEL_FILE}  |  "
                f"Run: python train_model.py  inside the backend folder")
    if not ALARM_FILE.exists():
        return f"alarm.wav not found: {ALARM_FILE}"
    return None


# ── Detection thread ───────────────────────────────────────────────────────────
def _detection_loop(stop_event: threading.Event):
    global latest_frame

    err = _preflight()
    if err:
        _set_error(err)
        with frame_lock:
            latest_frame = _make_error_frame(err, "Fix the issue above then press Start again.")
        return

    with state_lock:
        state["status"] = "initialising"
        state["error"]  = None
    _log("Loading TensorFlow and model — please wait…")

    # Load TensorFlow
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(str(MODEL_FILE))
        with state_lock:
            state["model_loaded"] = True
        _log(f"✓ Model loaded: {MODEL_FILE.name}")
    except ImportError:
        msg = "TensorFlow not installed. Run: pip install tensorflow"
        _set_error(msg)
        with frame_lock:
            latest_frame = _make_error_frame(msg)
        return
    except Exception as e:
        msg = f"Failed to load model: {e}"
        _set_error(msg)
        with frame_lock:
            latest_frame = _make_error_frame(msg)
        return

    # Load pygame alarm
    try:
        import pygame
        pygame.mixer.init()
        alarm_sound   = pygame.mixer.Sound(str(ALARM_FILE))
        alarm_playing = False
        _log("✓ Alarm audio ready")
    except Exception as e:
        _log(f"[WARNING] Audio unavailable ({e}) — visual alarm only")
        alarm_sound   = None
        alarm_playing = False

    # Load Haar cascades
    face_cascade      = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    left_eye_cascade  = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_lefteye_2splits.xml")
    right_eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_righteye_2splits.xml")

    # Open webcam
    _log("Opening webcam…")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        msg = "Cannot open webcam. Close other apps using the camera and try again."
        _set_error(msg)
        with frame_lock:
            latest_frame = _make_error_frame(msg)
        return

    with state_lock:
        state["status"]        = "active"
        state["session_start"] = datetime.now().isoformat()
        state["alert_count"]   = 0
        state["log"]           = [{"time": _now(), "msg": "✓ Camera active — detection running"}]
    _log("✓ Webcam open — streaming started")

    IMG_SIZE         = 64
    SCORE_MAX        = 30
    ALERT_THRESH     = 15
    drowsiness_score = 0
    prev_alert       = False
    prev_time        = time.time()

    try:
        while not stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

            eyes_this_frame = []

            for (fx, fy, fw, fh) in faces:
                cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), (255, 200, 0), 2)
                face_gray  = gray[fy:fy+fh, fx:fx+fw]
                face_color = frame[fy:fy+fh, fx:fx+fw]

                for (ex, ey, ew, eh) in (
                    list(left_eye_cascade.detectMultiScale(
                        face_gray, scaleFactor=1.15, minNeighbors=8, minSize=(25, 25)))
                    + list(right_eye_cascade.detectMultiScale(
                        face_gray, scaleFactor=1.15, minNeighbors=8, minSize=(25, 25)))
                ):
                    eye_crop = face_gray[ey:ey+eh, ex:ex+ew]
                    if eye_crop.size == 0:
                        continue
                    eye_in = cv2.resize(eye_crop, (IMG_SIZE, IMG_SIZE))
                    eye_in = eye_in.astype("float32") / 255.0
                    eye_in = eye_in[np.newaxis, :, :, np.newaxis]
                    prob_closed = float(model.predict(eye_in, verbose=0)[0][0])
                    label  = "Closed" if prob_closed >= 0.5 else "Open"
                    colour = (0, 0, 255) if label == "Closed" else (0, 255, 0)
                    eyes_this_frame.append(label)
                    cv2.rectangle(face_color, (ex, ey), (ex+ew, ey+eh), colour, 2)
                    cv2.putText(face_color, f"{label} {prob_closed:.2f}",
                                (ex, max(ey-6, 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, 1)

            # Score
            if eyes_this_frame:
                n = eyes_this_frame.count("Closed")
                if n >= max(1, len(eyes_this_frame) // 2 + 1) or \
                   (len(eyes_this_frame) == 1 and n == 1):
                    drowsiness_score = min(SCORE_MAX, drowsiness_score + 1)
                else:
                    drowsiness_score = max(0, drowsiness_score - 1)
            else:
                drowsiness_score = max(0, drowsiness_score - 1)

            is_alert = drowsiness_score >= ALERT_THRESH

            # Alarm
            if alarm_sound:
                if is_alert and not alarm_playing:
                    alarm_sound.play(loops=-1); alarm_playing = True
                elif not is_alert and alarm_playing:
                    alarm_sound.stop();         alarm_playing = False

            # Alert overlay
            if is_alert:
                ov = frame.copy()
                cv2.rectangle(ov, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), -1)
                frame = cv2.addWeighted(ov, 0.18, frame, 0.82, 0)
                cv2.putText(frame, "DROWSINESS ALERT!", (20, 48),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)

            # FPS
            curr_time = time.time()
            fps       = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time
            cv2.putText(frame, f"FPS {fps:.0f}",
                        (frame.shape[1]-90, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 230, 0), 2)

            # Push state
            with state_lock:
                state["drowsiness_score"] = drowsiness_score
                state["score_max"]        = SCORE_MAX
                state["fps"]              = round(fps, 1)
                state["eye_states"]       = eyes_this_frame
                state["faces_detected"]   = len(faces)
                state["alert"]            = is_alert
                state["status"]           = "alert" if is_alert else "active"
                state["session_duration"] = int(
                    (datetime.now() -
                     datetime.fromisoformat(state["session_start"])
                    ).total_seconds())
                if is_alert and not prev_alert:
                    state["alert_count"] += 1
                    state["log"].insert(0, {
                        "time": _now(),
                        "msg": f"⚠ Alert #{state['alert_count']} — eyes closed"})
                elif not is_alert and prev_alert:
                    state["log"].insert(0, {
                        "time": _now(),
                        "msg": "✓ Eyes open — driver alert"})
                state["log"] = state["log"][:50]

            prev_alert = is_alert
            _push_frame(frame)

    finally:
        if alarm_sound and alarm_playing:
            alarm_sound.stop()
        cap.release()
        with state_lock:
            if not stop_event.is_set():
                state["status"] = "error"
                state["error"]  = "Detection loop stopped unexpectedly."
            state["running"] = False
        _log("Session ended — camera released")


# ── Flask routes ───────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/preflight")
def api_preflight():
    err = _preflight()
    return jsonify({
        "ok":           err is None,
        "error":        err,
        "model_path":   str(MODEL_FILE),
        "model_exists": MODEL_FILE.exists(),
        "backend_dir":  str(BACKEND_DIR),
    })


@app.route("/api/start", methods=["POST"])
def api_start():
    global _thread, _stop_event
    with state_lock:
        if state["running"]:
            return jsonify({"ok": False, "error": "Already running"}), 400
    _stop_event = threading.Event()
    _thread     = threading.Thread(
        target=_detection_loop, args=(_stop_event,), daemon=True)
    with state_lock:
        state["running"]      = True
        state["error"]        = None
        state["model_loaded"] = False
    _thread.start()
    return jsonify({"ok": True})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    _stop_event.set()
    with state_lock:
        state["running"]          = False
        state["status"]           = "idle"
        state["drowsiness_score"] = 0
        state["alert"]            = False
        state["eye_states"]       = []
        state["faces_detected"]   = 0
        state["fps"]              = 0.0
        state["model_loaded"]     = False
    return jsonify({"ok": True})


@app.route("/api/status")
def api_status():
    with state_lock:
        return jsonify(dict(state))


@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            with frame_lock:
                frame = latest_frame
            if frame:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.033)
    return Response(generate(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  DrowsAI — Driver Drowsiness Detection  |  Web Dashboard")
    print(f"  Backend : {BACKEND_DIR}")
    if MODEL_FILE.exists():
        print(f"  Model   : {MODEL_FILE.name}  ✓ FOUND")
    else:
        print(f"  Model   : {MODEL_FILE.name}  ✗ NOT FOUND")
        print(f"  Fix     : Run train_model.py in {BACKEND_DIR}")
    print("  Open    : http://localhost:5000")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)