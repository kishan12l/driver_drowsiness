"""
Alarm Sound Generator  v4
Generates assets/alarm.wav — a two-tone urgent beep.
Run once:  python generate_alarm.py
"""
import os, wave, struct
import numpy as np

ALARM_PATH  = "assets/alarm.wav"
SAMPLE_RATE = 44100

def generate_alarm(path=ALARM_PATH, duration=1.5):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    samples = []
    for freq in [880, 1100]:
        half = int(SAMPLE_RATE * duration / 2)
        t    = np.linspace(0, duration / 2, half, endpoint=False)
        wave_data = (np.sin(2 * np.pi * freq * t) * 32767 * 0.8).astype(np.int16)
        fade = int(SAMPLE_RATE * 0.02)
        wave_data[:fade]  = (wave_data[:fade]  * np.linspace(0, 1, fade)).astype(np.int16)
        wave_data[-fade:] = (wave_data[-fade:] * np.linspace(1, 0, fade)).astype(np.int16)
        samples.extend(wave_data.tolist())
    with wave.open(path, "w") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SAMPLE_RATE)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    print(f"[✓] Alarm saved → {path}")

if __name__ == "__main__":
    generate_alarm()
