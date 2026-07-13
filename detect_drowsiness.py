"""
detect_drowsiness.py
----------------------
Real-time Driver Drowsiness Detection.

Pipeline:
    1. Capture video from the webcam using OpenCV.
    2. Detect the driver's face using a Haar Cascade classifier
       (haarcascade_frontalface_default.xml, bundled with opencv-python).
    3. Within the detected face region, detect the left and right eyes
       using Haar Cascades (haarcascade_lefteye_2splits.xml /
       haarcascade_righteye_2splits.xml).
    4. Crop each eye region, preprocess it (grayscale, resize to 64x64,
       normalize), and feed it to the trained CNN model
       (model/eye_state_cnn_model.h5) to classify Open vs Closed.
    5. Maintain a rolling "drowsiness score": increments while eyes are
       classified Closed, decrements while Open, clipped to a range.
       This naturally implements the temporal reasoning that the CNN+RNN
       sequence model was trained to learn, in a lightweight form suitable
       for real-time per-frame inference.
    6. If the score crosses a threshold (i.e., eyes have been closed for
       a sustained period -- not just a normal blink), trigger an audible
       alarm using pygame's mixer module, and display a red warning overlay
       on the video feed.

Run:
    python detect_drowsiness.py
Press 'q' to quit.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
import pygame

BASE_DIR = Path(__file__).resolve().parent
# Auto-detect whichever .h5 model file exists in the model/ folder.
# Works with any filename: drowsiness_model.h5, eye_state_cnn_model.h5, etc.
def _find_model_path(base: Path) -> Path:
    model_dir = base / "model"
    for name in ("eye_state_cnn_model.h5",
                 "drowsiness_model.h5",
                 "eye_state_cnn_model_final.h5",
                 "drowsiness_cnn_rnn_model.h5"):
        p = model_dir / name
        if p.exists():
            return p
    h5_files = list(model_dir.glob("*.h5"))
    if h5_files:
        return h5_files[0]
    return model_dir / "eye_state_cnn_model.h5"   # clear error if missing

MODEL_PATH = _find_model_path(BASE_DIR)
ALARM_PATH = BASE_DIR / "alarm" / "alarm.wav"

IMG_SIZE = 64

# --- Tunable thresholds ---
CLOSED_CONSEC_FRAMES_THRESHOLD = 15   # ~0.5-1s of sustained closure at typical webcam FPS
SCORE_INCREMENT = 1
SCORE_DECREMENT = 1
SCORE_MAX = 30
EYE_CLOSED_PROB_THRESHOLD = 0.5        # model output >= this means "Closed"


class DrowsinessDetector:
    def __init__(self):
        print("[INFO] Loading face/eye Haar Cascade classifiers...")
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.left_eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_lefteye_2splits.xml"
        )
        self.right_eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_righteye_2splits.xml"
        )

        if self.face_cascade.empty() or self.left_eye_cascade.empty() or self.right_eye_cascade.empty():
            raise IOError("Failed to load one or more Haar Cascade XML files.")

        print(f"[INFO] Loading trained CNN model from {MODEL_PATH} ...")
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. "
                f"Run `python train_model.py` first to train and save the model."
            )
        self.model = tf.keras.models.load_model(str(MODEL_PATH))

        print("[INFO] Initializing audio mixer for alarm sound...")
        pygame.mixer.init()
        if not ALARM_PATH.exists():
            raise FileNotFoundError(f"Alarm sound file not found at {ALARM_PATH}.")
        self.alarm_sound = pygame.mixer.Sound(str(ALARM_PATH))

        self.drowsiness_score = 0
        self.alarm_playing = False

    def preprocess_eye(self, eye_img):
        """Resize, grayscale-normalize, and reshape an eye crop for model input."""
        eye_img = cv2.resize(eye_img, (IMG_SIZE, IMG_SIZE))
        eye_img = eye_img.astype("float32") / 255.0
        eye_img = np.expand_dims(eye_img, axis=-1)   # channel dim
        eye_img = np.expand_dims(eye_img, axis=0)    # batch dim
        return eye_img

    def predict_eye_state(self, eye_img):
        """
        Returns (label, probability) where label is 'Open' or 'Closed'.
        Model output is sigmoid probability of class 'Closed' (since the
        training generator was configured with classes=['Open', 'Closed'],
        so Open=0, Closed=1).
        """
        processed = self.preprocess_eye(eye_img)
        prob_closed = float(self.model.predict(processed, verbose=0)[0][0])
        label = "Closed" if prob_closed >= EYE_CLOSED_PROB_THRESHOLD else "Open"
        return label, prob_closed

    def trigger_alarm(self):
        if not self.alarm_playing:
            self.alarm_sound.play(loops=-1)  # loop until stopped
            self.alarm_playing = True

    def stop_alarm(self):
        if self.alarm_playing:
            self.alarm_sound.stop()
            self.alarm_playing = False

    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise IOError("Cannot access webcam. Check camera permissions/index.")

        print("[INFO] Starting webcam feed. Press 'q' to quit.")
        prev_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARNING] Failed to grab frame from webcam.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
            )

            eyes_detected_this_frame = []

            for (fx, fy, fw, fh) in faces:
                cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 200, 0), 2)
                face_gray = gray[fy:fy + fh, fx:fx + fw]
                face_color = frame[fy:fy + fh, fx:fx + fw]

                left_eyes = self.left_eye_cascade.detectMultiScale(
                    face_gray, scaleFactor=1.15, minNeighbors=8, minSize=(25, 25)
                )
                right_eyes = self.right_eye_cascade.detectMultiScale(
                    face_gray, scaleFactor=1.15, minNeighbors=8, minSize=(25, 25)
                )

                for (ex, ey, ew, eh) in list(left_eyes) + list(right_eyes):
                    eye_crop = face_gray[ey:ey + eh, ex:ex + ew]
                    if eye_crop.size == 0:
                        continue

                    label, prob = self.predict_eye_state(eye_crop)
                    eyes_detected_this_frame.append(label)

                    color = (0, 0, 255) if label == "Closed" else (0, 255, 0)
                    cv2.rectangle(face_color, (ex, ey), (ex + ew, ey + eh), color, 2)
                    cv2.putText(face_color, f"{label} ({prob:.2f})", (ex, ey - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            # --- Drowsiness scoring logic ---
            if eyes_detected_this_frame:
                # If majority of detected eyes are closed this frame, count it as a "closed" frame
                closed_count = eyes_detected_this_frame.count("Closed")
                if closed_count >= max(1, len(eyes_detected_this_frame) // 2 + 1) or \
                   (len(eyes_detected_this_frame) == 1 and closed_count == 1):
                    self.drowsiness_score = min(SCORE_MAX, self.drowsiness_score + SCORE_INCREMENT)
                else:
                    self.drowsiness_score = max(0, self.drowsiness_score - SCORE_DECREMENT)
            else:
                # No eyes detected (face turned away, poor lighting) -- decay score slowly
                self.drowsiness_score = max(0, self.drowsiness_score - SCORE_DECREMENT)

            # --- Alarm decision ---
            if self.drowsiness_score >= CLOSED_CONSEC_FRAMES_THRESHOLD:
                self.trigger_alarm()
                cv2.putText(frame, "DROWSINESS ALERT! WAKE UP!", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), -1)
                frame = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)
            else:
                self.stop_alarm()

            # --- HUD ---
            cv2.putText(frame, f"Drowsiness Score: {self.drowsiness_score}/{SCORE_MAX}",
                        (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time
            cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 120, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            cv2.imshow("Driver Drowsiness Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self.stop_alarm()
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Webcam released. Exiting.")


if __name__ == "__main__":
    detector = DrowsinessDetector()
    detector.run()