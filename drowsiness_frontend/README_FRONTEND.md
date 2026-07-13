# DrowsAI — Web Dashboard (Frontend)

A real-time browser dashboard for the Driver Drowsiness Detection system,
built as a **separate layer on top of the existing backend** — no existing
backend files were modified.

---

## How It Fits Together

```
drowsiness_detection/      ← existing backend (UNCHANGED)
    detect_drowsiness.py
    model/
    alarm/
    ...

drowsiness_frontend/       ← this new folder
    app.py                 ← Flask bridge server (imports from backend)
    templates/index.html   ← Single-page dashboard
    static/css/style.css   ← Automotive HUD design
    static/js/dashboard.js ← Live polling + gauge animation
    requirements_frontend.txt
    README_FRONTEND.md
```

`app.py` imports `DrowsinessDetector` from the existing
`detect_drowsiness.py` (by adding the backend folder to `sys.path`), runs it
in a background thread, and exposes three endpoints the browser uses:

| Endpoint         | Method | Purpose                                           |
|------------------|--------|---------------------------------------------------|
| `/`              | GET    | Serves the dashboard HTML                         |
| `/api/start`     | POST   | Starts the detection background thread            |
| `/api/stop`      | POST   | Stops detection, resets state                     |
| `/api/status`    | GET    | Returns JSON: score, fps, eye states, alerts, log |
| `/video_feed`    | GET    | MJPEG stream consumed by `<img>` in the browser   |

---

## Dashboard Features

- **Tachometer-style alertness gauge** — SVG arc that sweeps from cyan
  (alert) through amber (warning) to red (drowsy) as the score rises.
- **Live MJPEG camera feed** — the annotated webcam stream (face box, eye
  boxes, Open/Closed labels) streamed directly into the browser.
- **Real-time event log** — timestamped list of alert triggers and
  recoveries, scrollable, colour-coded red/cyan.
- **Drowsiness scorebar** — a gradient progress bar with a threshold marker
  at 50%, showing exactly how close the driver is to triggering an alarm.
- **Session stats** — alerts fired, session duration, current score, face count.
- **Red flash overlay** — the camera pane pulses red with a "DROWSINESS
  DETECTED" banner when the alarm is active.
- **Error toast** — displays model-not-found or webcam errors clearly.
- **Responsive** — reflows to a single column on narrow screens.

---

## Step-by-Step: How to Run the Frontend

### Prerequisites
Complete the full backend setup first:
- Python virtual environment created and activated
- `drowsiness_detection/requirements.txt` installed
- Model trained (`python train_model.py` run inside `drowsiness_detection/`)

### Step 1 — Install Flask (one extra package)

With your existing virtual environment **already activated**, run from the
`drowsiness_frontend/` folder:

```bash
pip install -r requirements_frontend.txt
```

This installs only Flask. All other dependencies (TensorFlow, OpenCV,
pygame, etc.) are already installed from the backend step.

### Step 2 — Verify folder layout

Make sure your project looks like this (both folders side-by-side):

```
your_project/
├── drowsiness_detection/
│   ├── detect_drowsiness.py   ← must exist
│   ├── model/
│   │   └── eye_state_cnn_model.h5   ← must exist (run train_model.py first)
│   └── alarm/
│       └── alarm.wav
└── drowsiness_frontend/
    ├── app.py
    ├── templates/
    │   └── index.html
    ├── static/
    │   ├── css/style.css
    │   └── js/dashboard.js
    └── requirements_frontend.txt
```

`app.py` automatically looks for `drowsiness_detection/` one level up from
itself, so as long as both folders share the same parent, no path changes
are needed.

### Step 3 — Start the Flask server

```bash
cd drowsiness_frontend
python app.py
```

You should see:
```
=======================================================
  Driver Drowsiness Detection  —  Web Dashboard
  Open http://localhost:5000 in your browser
=======================================================
 * Running on http://0.0.0.0:5000
```

### Step 4 — Open the dashboard

Open your browser and go to:
```
http://localhost:5000
```

You'll see the DrowsAI dashboard with the camera idle screen.

### Step 5 — Start monitoring

Click the **Start Monitoring** button (cyan button at the bottom of the
camera panel). The system will:
1. Load the face/eye cascade classifiers
2. Load the trained CNN model from `../drowsiness_detection/model/`
3. Open your webcam
4. Begin streaming the annotated feed to your browser

The status pill in the top bar changes to **"Monitoring Active"**, the
alertness gauge starts animating, and the session clock begins counting.

### Step 6 — Observe detection

- When your eyes are open: the gauge stays in the **cyan zone** (high
  alertness %), the scorebar stays low.
- When you close your eyes for ~0.5–1 second: the gauge sweeps toward red,
  the scorebar fills, and if sustained, the camera pane flashes red with
  **"DROWSINESS DETECTED"** and the alarm plays through your speakers.
- The event log on the right records each alert trigger and recovery with
  timestamps.

### Step 7 — Stop

Click **Stop** to end the session, stop the alarm, and release the webcam.
The dashboard returns to idle state; stats from the session remain visible
until you start a new session.

---

## Running on a Different Port

```bash
python app.py --port 8080
```

Or edit the last line of `app.py`:
```python
app.run(host="0.0.0.0", port=8080, ...)
```

## Running on a Remote Machine / Raspberry Pi

If `app.py` runs on a headless machine (e.g. a Raspberry Pi in the car),
access the dashboard from any device on the same network:
```
http://<raspberry-pi-ip>:5000
```
The MJPEG stream and REST polling both work over the local network.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: detect_drowsiness` | Ensure `drowsiness_frontend/` and `drowsiness_detection/` share the same parent folder |
| `Model file not found` | Run `python train_model.py` inside `drowsiness_detection/` first |
| Blank camera feed in browser | Try a different browser (Chrome/Firefox work best with MJPEG); check webcam permissions in browser settings |
| `Address already in use` | Another process is using port 5000. Run `python app.py` and edit port to 5001 |
| Alarm plays but no video in browser | The MJPEG stream may be blocked by a browser extension — try incognito mode |
| Gauge stuck at 100% | Detection started fine but the model is classifying all eyes as Open — this is correct behaviour until a closed-eye event occurs |
