"""
inference.py — Real-time ASL Inference + OSC → TouchDesigner
-------------------------------------------------------------
Loads the trained TorchScript model, runs predictions on live webcam,
and broadcasts results over OSC so TouchDesigner can display captions.

OSC messages sent to 127.0.0.1:9000 (configurable):
  /asl/letter   (string)  — predicted letter, e.g. "A"
  /asl/conf     (float)   — confidence 0.0–1.0
  /asl/word     (string)  — accumulated word buffer
  /asl/active   (int)     — 1 if hand detected, 0 if not

Usage:
    python inference.py [--host 127.0.0.1] [--port 9000] [--no-osc]
"""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from pythonosc import udp_client

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH    = Path("models/asl_mlp.pt")
LABEL_MAP_PATH= Path("models/label_map.json")

CONF_THRESHOLD  = 0.75       # minimum confidence to accept a prediction
SMOOTH_WINDOW   = 6         # frames to majority-vote over (reduces flicker)
DEBOUNCE_SEC    = 0.6        # seconds a letter must be stable before appending to word
WORD_TIMEOUT_SEC= 1.5        # seconds of no hand → commit word to sentence buffer
MAX_SENTENCE    = 80         # max characters in sentence display
OSC_HOST        = "127.0.0.1"
OSC_PORT        = 9000
# ──────────────────────────────────────────────────────────────────────────────

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles


def extract_landmarks(hand_landmarks) -> np.ndarray:
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark], dtype=np.float32)
    pts -= pts[0]
    max_dist = np.max(np.linalg.norm(pts, axis=1)) + 1e-6
    pts /= max_dist
    return pts.flatten()


def majority_vote(history: deque) -> tuple[str | None, float]:
    """Returns the most common letter in the deque and its frequency."""
    if not history:
        return None, 0.0
    counts: dict[str, int] = {}
    for item in history:
        counts[item] = counts.get(item, 0) + 1
    best = max(counts, key=counts.get)
    return best, counts[best] / len(history)


def draw_caption_panel(frame, letter, conf, word_buf, sentence, hand_active):
    h, w = frame.shape[:2]

    # Semi-transparent bottom bar
    panel_h = 110
    panel   = frame[h - panel_h:, :].copy()
    cv2.rectangle(panel, (0, 0), (w, panel_h), (15, 15, 15), -1)
    cv2.addWeighted(panel, 0.75, frame[h - panel_h:, :], 0.25, 0,
                    frame[h - panel_h:, :])

    # Hand status dot
    dot_color = (0, 220, 100) if hand_active else (80, 80, 80)
    cv2.circle(frame, (w - 20, h - panel_h + 16), 7, dot_color, -1)

    if letter and hand_active:
        # Big letter
        cv2.putText(frame, letter, (24, h - panel_h + 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.8, (255, 255, 255), 4)

        # Confidence bar
        bar_x, bar_y, bar_h_px = 100, h - panel_h + 18, 18
        bar_w = 200
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h_px),
                      (60, 60, 60), -1)
        fill = int(bar_w * conf)
        bar_color = (0, 220, 100) if conf >= CONF_THRESHOLD else (0, 140, 255)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h_px),
                      bar_color, -1)
        cv2.putText(frame, f"{conf*100:.0f}%", (bar_x + bar_w + 8, bar_y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    # Word buffer
    word_display = f"Word: {word_buf}" if word_buf else "Word: ..."
    cv2.putText(frame, word_display, (100, h - panel_h + 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)

    # Sentence buffer
    sentence_display = sentence[-MAX_SENTENCE:] if sentence else ""
    cv2.putText(frame, sentence_display, (24, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 200, 255), 1)

    # Controls hint
    cv2.putText(frame, "SPACE=space  BKSP=delete  C=clear  Q=quit",
                (w // 2 - 220, h - panel_h + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 100, 100), 1)


def run(osc_host: str, osc_port: int, no_osc: bool):
    # Load model + label map
    if not MODEL_PATH.exists():
        print(f"[ERROR] Model not found at {MODEL_PATH}. Run train.py first.")
        return
    model = torch.jit.load(str(MODEL_PATH)).eval()

    with open(LABEL_MAP_PATH) as f:
        inv_map: dict[str, str] = json.load(f)   # {"0": "A", "1": "B", ...}

    osc = None
    if not no_osc:
        try:
            osc = udp_client.SimpleUDPClient(osc_host, osc_port)
            print(f"OSC → {osc_host}:{osc_port}")
        except Exception as e:
            print(f"[WARN] OSC init failed: {e}. Continuing without OSC.")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    pred_history: deque[str] = deque(maxlen=SMOOTH_WINDOW)
    word_buffer   = ""
    sentence      = ""
    last_letter   = None
    letter_since  = 0.0
    last_hand_time= time.time()

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.65,
    ) as hands:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            now  = time.time()
            letter, conf = None, 0.0
            hand_active  = False

            if result.multi_hand_landmarks:
                hand_active = True
                last_hand_time = now
                hl = result.multi_hand_landmarks[0]

                # Draw landmarks
                mp_drawing.draw_landmarks(
                    frame, hl, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

                # Inference
                features = torch.tensor(extract_landmarks(hl)).unsqueeze(0)
                with torch.no_grad():
                    logits = model(features)
                    probs  = torch.softmax(logits, dim=-1)[0]
                    idx    = int(probs.argmax().item())
                    conf   = float(probs[idx].item())

                raw_letter = inv_map[str(idx)]
                pred_history.append(raw_letter if conf >= CONF_THRESHOLD else "_")

                letter, vote_ratio = majority_vote(pred_history)
                if letter == "_" or vote_ratio < 0.6:
                    letter = None

            else:
                # Hand disappeared — check if we should commit word
                if now - last_hand_time > WORD_TIMEOUT_SEC and word_buffer:
                    sentence = (sentence + " " + word_buffer).strip()
                    sentence = sentence[-MAX_SENTENCE:]
                    word_buffer = ""
                    last_letter = None
                    if osc:
                        osc.send_message("/asl/word", word_buffer)

            # Debounce: only append when the same letter is stable for DEBOUNCE_SEC
            if letter:
                if letter != last_letter:
                    last_letter  = letter
                    letter_since = now
                elif now - letter_since >= DEBOUNCE_SEC:
                    word_buffer += letter
                    letter_since = now     # reset so it doesn't keep appending

            # OSC broadcast
            if osc:
                osc.send_message("/asl/letter", letter or "")
                osc.send_message("/asl/conf",   conf)
                osc.send_message("/asl/word",   word_buffer)
                osc.send_message("/asl/active", int(hand_active))

            draw_caption_panel(frame, letter, conf, word_buffer, sentence, hand_active)
            cv2.imshow("ASL Translator", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == 32:          # SPACE → add space to sentence
                sentence = (sentence + " " + word_buffer).strip() + " "
                sentence = sentence[-MAX_SENTENCE:]
                word_buffer = ""
                last_letter = None
            elif key == 8:           # BACKSPACE → delete last char from word
                word_buffer = word_buffer[:-1]
            elif key == ord('c'):    # C → clear sentence
                sentence    = ""
                word_buffer = ""
                last_letter = None

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host",   default=OSC_HOST)
    parser.add_argument("--port",   type=int, default=OSC_PORT)
    parser.add_argument("--no-osc", action="store_true",
                        help="Disable OSC output (standalone mode)")
    args = parser.parse_args()
    run(args.host, args.port, args.no_osc)