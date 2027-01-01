"""
collect_data.py — ASL Alphabet Data Collector
----------------------------------------------
Records hand landmark data for each ASL letter.
Press the letter key to start recording samples for that class.
Press 'q' to quit.

Output: data/landmarks.csv
         data/labels.csv
"""

import cv2
import mediapipe as mp
import numpy as np
import csv
import os
import time
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
SAMPLES_PER_LETTER = 200          # frames to capture per class
DATA_DIR = Path("data")
LANDMARK_FILE = DATA_DIR / "landmarks.csv"
LABEL_FILE    = DATA_DIR / "labels.csv"
VALID_KEYS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
COUNTDOWN_SEC = 2                  # seconds to hold pose before capture starts
# ──────────────────────────────────────────────────────────────────────────────

mp_hands    = mp.solutions.hands
mp_drawing  = mp.solutions.drawing_utils
mp_styles   = mp.solutions.drawing_styles

DATA_DIR.mkdir(exist_ok=True)

def extract_landmarks(hand_landmarks) -> np.ndarray:
    """
    Returns a (63,) float32 array: 21 landmarks × (x, y, z).
    Normalised so that the wrist sits at origin and the hand
    is scale-invariant (divided by max L2 distance from wrist).
    """
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark], dtype=np.float32)

    # Translate: wrist (index 0) to origin
    pts -= pts[0]

    # Scale: divide by max distance from wrist
    max_dist = np.max(np.linalg.norm(pts, axis=1)) + 1e-6
    pts /= max_dist

    return pts.flatten()   # (63,)


def collect():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Load existing data counts per label
    existing_counts: dict[str, int] = {}
    if LANDMARK_FILE.exists():
        with open(LABEL_FILE) as f:
            for row in csv.reader(f):
                if row:
                    lbl = row[0]
                    existing_counts[lbl] = existing_counts.get(lbl, 0) + 1

    landmark_writer = open(LANDMARK_FILE, "a", newline="")
    label_writer    = open(LABEL_FILE,    "a", newline="")
    lm_csv = csv.writer(landmark_writer)
    lb_csv = csv.writer(label_writer)

    state = "IDLE"          # IDLE | COUNTDOWN | RECORDING
    active_letter = None
    captured = 0
    countdown_start = 0

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    ) as hands:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            h, w = frame.shape[:2]
            overlay = frame.copy()

            # ── Draw landmarks ───────────────────────────────────────────
            hand_data = None
            if result.multi_hand_landmarks:
                for hl in result.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        overlay, hl, mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )
                hand_data = extract_landmarks(result.multi_hand_landmarks[0])

            cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

            # ── State machine ────────────────────────────────────────────
            now = time.time()

            if state == "IDLE":
                msg = "Press A-Z to record a letter  |  esc to quit"
                cv2.putText(frame, msg, (20, h - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            elif state == "COUNTDOWN":
                elapsed = now - countdown_start
                remaining = max(0, COUNTDOWN_SEC - elapsed)
                msg = f"[{active_letter}]  Hold sign... starting in {remaining:.1f}s"
                cv2.putText(frame, msg, (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
                if elapsed >= COUNTDOWN_SEC:
                    state = "RECORDING"
                    captured = 0

            elif state == "RECORDING":
                progress = captured / SAMPLES_PER_LETTER
                bar_w    = int((w - 40) * progress)
                cv2.rectangle(frame, (20, h - 30), (w - 20, h - 10), (50, 50, 50), -1)
                cv2.rectangle(frame, (20, h - 30), (20 + bar_w, h - 10), (0, 220, 100), -1)
                msg = f"Recording [{active_letter}]  {captured}/{SAMPLES_PER_LETTER}"
                cv2.putText(frame, msg, (20, h - 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 100), 2)

                if hand_data is not None:
                    lm_csv.writerow(hand_data.tolist())
                    lb_csv.writerow([active_letter])
                    landmark_writer.flush()
                    label_writer.flush()
                    captured += 1

                if captured >= SAMPLES_PER_LETTER:
                    existing_counts[active_letter] = existing_counts.get(active_letter, 0) + captured
                    state = "IDLE"
                    active_letter = None

            # ── Sample count sidebar ─────────────────────────────────────
            y = 30
            cv2.putText(frame, "Samples collected:", (w - 220, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
            for letter in sorted(existing_counts):
                y += 18
                count = existing_counts[letter]
                color = (0, 220, 100) if count >= SAMPLES_PER_LETTER else (100, 150, 255)
                cv2.putText(frame, f"{letter}: {count}", (w - 200, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            cv2.imshow("ASL Data Collector", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            elif state == "IDLE":
                letter = chr(key).upper() if 32 <= key <= 126 else None
                if letter and letter in VALID_KEYS:
                    active_letter = letter
                    state = "COUNTDOWN"
                    countdown_start = time.time()

    cap.release()
    cv2.destroyAllWindows()
    landmark_writer.close()
    label_writer.close()
    print(f"\nDone. Data saved to {LANDMARK_FILE} and {LABEL_FILE}")
    for k, v in sorted(existing_counts.items()):
        print(f"  {k}: {v} samples")


if __name__ == "__main__":
    collect()