"""
inference_words.py — Real-time ASL Word Inference + OSC → TouchDesigner
-----------------------------------------------------------------------
Loads the trained LSTM, maintains a rolling 30-frame landmark buffer,
classifies the current sign, and broadcasts results over OSC.

OSC messages sent to 127.0.0.1:9000 (configurable):
  /asl/word     (string)  — predicted word, e.g. "hello"
  /asl/conf     (float)   — confidence 0.0–1.0
  /asl/active   (int)     — 1 if hand detected, 0 if not
  /asl/sentence (string)  — accumulated sentence buffer

Usage:
    python inference_words.py [--host 127.0.0.1] [--port 9000] [--no-osc]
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
MODEL_PATH      = Path("models/asl_lstm.pt")
LABEL_MAP_PATH  = Path("models/word_label_map.json")

SEQUENCE_LEN    = 30        # must match training
INPUT_DIM       = 63

CONF_THRESHOLD  = 0.70
PRED_INTERVAL   = 3         # frames between predictions (saves CPU)
SMOOTH_WINDOW   = 5         # predictions to majority-vote over
DEBOUNCE_SEC    = 0.8       # word must be stable this long before committing
COOLDOWN_SEC    = 1.5       # ignore same word for this long after commit
SENTENCE_TIMEOUT= 6.0       # seconds of no hand → end sentence
MAX_SENTENCE    = 80
OSC_HOST        = "127.0.0.1"
OSC_PORT        = 9000
# ──────────────────────────────────────────────────────────────────────────────

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles


def extract_landmarks(hand_landmarks) -> np.ndarray:
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
                   dtype=np.float32)
    pts -= pts[0]
    max_dist = np.max(np.linalg.norm(pts, axis=1)) + 1e-6
    pts /= max_dist
    return pts.flatten()


def majority_vote(history: deque) -> tuple[str | None, float]:
    if not history:
        return None, 0.0
    counts: dict[str, int] = {}
    for item in history:
        counts[item] = counts.get(item, 0) + 1
    best = max(counts, key=counts.get)
    return best, counts[best] / len(history)


def draw_caption_panel(frame, word, conf, sentence, hand_active, buffer_fill):
    h, w = frame.shape[:2]

    panel_h = 130
    panel   = frame[h - panel_h:, :].copy()
    cv2.rectangle(panel, (0, 0), (w, panel_h), (15, 15, 15), -1)
    cv2.addWeighted(panel, 0.75, frame[h - panel_h:, :], 0.25, 0,
                    frame[h - panel_h:, :])

    # Hand status dot
    dot_color = (0, 220, 100) if hand_active else (80, 80, 80)
    cv2.circle(frame, (w - 20, h - panel_h + 16), 7, dot_color, -1)

    # Buffer fill indicator (how full the 30-frame window is)
    buf_x, buf_y, buf_w_max = 24, h - panel_h + 12, 200
    cv2.rectangle(frame, (buf_x, buf_y), (buf_x + buf_w_max, buf_y + 8),
                  (60, 60, 60), -1)
    fill_w = int(buf_w_max * buffer_fill)
    cv2.rectangle(frame, (buf_x, buf_y), (buf_x + fill_w, buf_y + 8),
                  (120, 160, 220), -1)
    cv2.putText(frame, "buffer", (buf_x + buf_w_max + 8, buf_y + 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)

    if word and hand_active:
        cv2.putText(frame, word.upper(), (24, h - panel_h + 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3)

        # Confidence bar
        bar_x = w - 260
        bar_y = h - panel_h + 50
        bar_w = 220
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 20),
                      (60, 60, 60), -1)
        fill = int(bar_w * conf)
        bar_color = (0, 220, 100) if conf >= CONF_THRESHOLD else (0, 140, 255)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + 20),
                      bar_color, -1)
        cv2.putText(frame, f"{conf*100:.0f}%", (bar_x + bar_w + 8, bar_y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    # Sentence buffer
    sentence_display = sentence[-MAX_SENTENCE:] if sentence else "..."
    cv2.putText(frame, sentence_display, (24, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (160, 200, 255), 2)

    cv2.putText(frame, "SPACE=commit  BKSP=undo word  C=clear  Q=quit",
                (w // 2 - 240, h - panel_h + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 100, 100), 1)


def run(osc_host: str, osc_port: int, no_osc: bool):
    if not MODEL_PATH.exists():
        print(f"[ERROR] Model not found at {MODEL_PATH}. Run train_lstm.py first.")
        return
    model = torch.jit.load(str(MODEL_PATH)).eval()

    with open(LABEL_MAP_PATH) as f:
        inv_map: dict[str, str] = json.load(f)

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

    frame_buffer : deque[np.ndarray] = deque(maxlen=SEQUENCE_LEN)
    pred_history : deque[str]        = deque(maxlen=SMOOTH_WINDOW)
    sentence      = ""
    last_word     = None
    word_since    = 0.0
    last_commit   = ("", 0.0)        # (word, time)
    last_hand_time= time.time()
    frame_count   = 0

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

            frame  = cv2.flip(frame, 1)
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            now         = time.time()
            hand_active = False
            word, conf  = None, 0.0
            frame_count += 1

            if result.multi_hand_landmarks:
                hand_active    = True
                last_hand_time = now
                hl = result.multi_hand_landmarks[0]

                mp_drawing.draw_landmarks(
                    frame, hl, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )
                frame_buffer.append(extract_landmarks(hl))
            else:
                # Hand missing — slowly drain buffer
                if frame_buffer:
                    frame_buffer.append(np.zeros(INPUT_DIM, dtype=np.float32))

                # End sentence after long pause (visual reset only; OSC keeps it)
                if now - last_hand_time > SENTENCE_TIMEOUT:
                    pred_history.clear()
                    last_word = None

            # Run prediction every PRED_INTERVAL frames once buffer is full enough
            if (len(frame_buffer) >= SEQUENCE_LEN
                    and frame_count % PRED_INTERVAL == 0):
                seq = np.stack(list(frame_buffer), axis=0)  # (30, 63)

                # Skip prediction if too many zero (no-hand) frames
                non_zero = np.sum(np.any(seq != 0, axis=1))
                if non_zero >= SEQUENCE_LEN // 2:
                    x = torch.from_numpy(seq).unsqueeze(0)  # (1, 30, 63)
                    with torch.no_grad():
                        logits = model(x)
                        probs  = torch.softmax(logits, dim=-1)[0]
                        idx    = int(probs.argmax().item())
                        conf   = float(probs[idx].item())

                    raw_word = inv_map[str(idx)]
                    pred_history.append(raw_word if conf >= CONF_THRESHOLD else "_")

            voted, vote_ratio = majority_vote(pred_history)
            if voted and voted != "_" and vote_ratio >= 0.6:
                word = voted

            # Debounce + cooldown: only commit a word once when stable
            if word:
                if word != last_word:
                    last_word  = word
                    word_since = now
                elif (now - word_since >= DEBOUNCE_SEC
                      and not (word == last_commit[0]
                               and now - last_commit[1] < COOLDOWN_SEC)):
                    sentence = (sentence + " " + word).strip()
                    sentence = sentence[-MAX_SENTENCE:]
                    last_commit = (word, now)
                    word_since  = now

            # OSC broadcast
            if osc:
                osc.send_message("/asl/word",     word or "")
                osc.send_message("/asl/conf",     conf)
                osc.send_message("/asl/active",   int(hand_active))
                osc.send_message("/asl/sentence", sentence)

            buf_fill = len(frame_buffer) / SEQUENCE_LEN
            draw_caption_panel(frame, word, conf, sentence, hand_active, buf_fill)
            cv2.imshow("ASL Word Translator", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == 32:                         # SPACE — force-commit current word
                if word:
                    sentence = (sentence + " " + word).strip()
                    sentence = sentence[-MAX_SENTENCE:]
                    last_commit = (word, now)
            elif key == 8:                          # BACKSPACE — remove last word
                sentence = " ".join(sentence.split(" ")[:-1])
            elif key == ord('c'):                   # C — clear
                sentence = ""
                pred_history.clear()
                last_word = None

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
