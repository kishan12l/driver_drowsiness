# 🚗 Driver Drowsiness Detection System  v4

Real-time eye-state classification using **CNN + LSTM** with OpenCV face detection and an audible alarm.

---

## 📁 Project structure

```
drowsiness_detection/
├── train_model.py          ← STEP 1 — train the model
├── evaluate_model.py       ← STEP 2 — test accuracy / ROC / confusion matrix
├── detect_drowsiness.py    ← STEP 3 — live webcam detection
├── generate_alarm.py       ← run once to create alarm.wav
├── prepare_dataset.py      ← only needed if your folder names differ
├── requirements.txt
├── data/
│   ├── open/               ← eye-open images (Kaggle dataset)
│   └── closed/             ← eye-closed images (Kaggle dataset)
├── models/
│   └── drowsiness_model.h5 ← saved after training
├── assets/
│   └── alarm.wav
└── plots/
    ├── training_curves.png
    └── evaluation.png
```

> **All 5 Python files are fully self-contained.**
> None of them import from each other, so there are no cross-file import errors.

---

## ⚙️ Setup (one time)

```bash
pip install -r requirements.txt
python generate_alarm.py
```

---

## 📦 Kaggle dataset

Your dataset already has `open/` and `closed/` folders inside `data/`.
No changes needed — just make sure the structure is:

```
data/
  open/    ← all open-eye images here
  closed/  ← all closed-eye images here
```

If your Kaggle folders have different names (e.g. `Open_Eye`, `Closed_Eye`):
```bash
python prepare_dataset.py --src_open data/Open_Eye --src_closed data/Closed_Eye
```

---

## 🏋️ Step 1 — Train

```bash
python train_model.py --data_dir data --epochs 30 --batch_size 32
```

- Best model auto-saved to `models/drowsiness_model.h5`
- Training curves saved to `plots/training_curves.png`

---

## 📊 Step 2 — Evaluate

```bash
python evaluate_model.py --data_dir data
```

Generates `plots/evaluation.png` with:
- Confusion matrix
- ROC curve + AUC
- Prediction probability distribution

---

## 🎥 Step 3 — Live Detection

```bash
python detect_drowsiness.py
```

Press **Q** to quit. To run on a video file:
```bash
python detect_drowsiness.py --source path/to/video.mp4
```

---

## 🔧 Tuning

| Parameter | File | Default | Effect |
|-----------|------|---------|--------|
| `CONSEC_FRAMES` | detect_drowsiness.py | 20 | Frames before alarm triggers |
| `CONFIDENCE_THRESH` | detect_drowsiness.py | 0.65 | Model probability cutoff |
| `EPOCHS` | train_model.py | 30 | Training epochs |
| `SEQ_LEN` | both files | 10 | LSTM temporal window |
