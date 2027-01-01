"""
collect_sequences.py — ASL Word Sequence Recorder
--------------------------------------------------
Records 30-frame landmark sequences for each target word.
Press the number shown on screen to start recording that word.
Sign the word naturally each time the countdown starts.

Output:
    D:/asl_data/my_sequences/<word>/<seq_id>.npy   shape (30, 63)
    D:/asl_data/my_sequence_labels.csv

Usage:
    python collect_sequences.py
"""

import cv2
import mediapipe as mp
import numpy as np
import csv
import time
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
SEQ_DIR        = Path("D:/asl_data/my_sequences")
LABEL_FILE     = Path("D:/asl_data/my_sequence_labels.csv")
SEQUENCE_LEN   = 30       # frames to capture per sequence
SEQUENCES_PER_WORD = 50   # how many times you sign each word
COUNTDOWN_SEC  = 2.0      # seconds between sequences to reposition
FPS_TARGET     = 15       # capture rate (lower = easier to sign in time)

TARGET_WORDS = [
    "hello", "thank you", "please", "sorry", "yes", "no",
    "help", "good", "morning", "name", "nice", "meet",
    "you", "me", "want", "more", "water", "food", "stop", "again"
]
# ──────────────────────────────────────────────────────────────────────────────

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles


def extract_landmarks(hand_landmarks) -> np.ndarray:
    pts = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32
    )
    pts -= pts[0]
    max_dist = np.max(np.linalg.norm(pts, axis=1)) + 1e-6
    pts /= max_dist
    return pts.flatten()


def load_existing_counts() -> dict[str, int]:
    counts = {}
    if LABEL_FILE.exists():
        with open(LABEL_FILE) as f:
            for row in csv.reader(f):
                if row:
                    word = row[0]
                    counts[word] = counts.get(word, 0) + 1
    return counts


def draw_menu(frame, words, counts, selected=None):
    h, w = frame.shape[:2]

    # Dark overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    cv2.putText(frame, "ASL WORD RECORDER", (w//2 - 180, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(frame, "Press number to record that word  |  ESC to quit",
                (w//2 - 280, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    cols = 4
    start_y = 110
    cell_w  = w // cols
    cell_h  = 60

    for i, word in enumerate(words):
        col = i % cols
        row = i // cols
        x   = col * cell_w + 10
        y   = start_y + row * cell_h

        count   = counts.get(word, 0)
        done    = count >= SEQUENCES_PER_WORD
        color   = (0, 220, 100) if done else (100, 150, 255)
        bg      = (20, 60, 20)  if done else (20, 20, 60)

        cv2.rectangle(frame, (x, y), (x + cell_w - 20, y + cell_h - 10), bg, -1)
        cv2.rectangle(frame, (x, y), (x + cell_w - 20, y + cell_h - 10), color, 1)

        cv2.putText(frame, f"{i+1}. {word}", (x + 8, y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        bar_w = int((cell_w - 30) * min(count / SEQUENCES_PER_WORD, 1.0))
        cv2.rectangle(frame, (x + 8, y + 32), (x + cell_w - 22, y + 44),
                      (40, 40, 40), -1)
        cv2.rectangle(frame, (x + 8, y + 32), (x + 8 + bar_w, y + 44),
                      color, -1)
        cv2.putText(frame, f"{count}/{SEQUENCES_PER_WORD}", (x + 8, y + 54),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)

    # Overall progress
    total_done = sum(1 for w in words if counts.get(w, 0) >= SEQUENCES_PER_WORD)
    cv2.putText(frame, f"Words complete: {total_done}/{len(words)}",
                (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)


def record_word(cap, hands, word: str, existing_count: int,
                label_writer, seq_dir: Path) -> int:
    """Record SEQUENCES_PER_WORD sequences for one word. Returns number recorded."""
    seq_dir.mkdir(parents=True, exist_ok=True)
    recorded   = existing_count
    needed     = SEQUENCES_PER_WORD - existing_count
    frame_delay= int(1000 / FPS_TARGET)

    state      = "COUNTDOWN"
    countdown_start = time.time()
    current_seq     = []
    seq_in_session  = 0

    print(f"\n  Recording '{word}' — need {needed} more sequences")
    print(f"  Sign the word naturally each time. ESC to go back to menu.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame  = cv2.flip(frame, 1)
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        h, w   = frame.shape[:2]

        hand_data = None
        if result.multi_hand_landmarks:
            for hl in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hl, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )
            hand_data = extract_landmarks(result.multi_hand_landmarks[0])

        now = time.time()

        # ── Header bar ───────────────────────────────────────────────
        cv2.rectangle(frame, (0, 0), (w, 55), (0, 0, 0), -1)
        cv2.putText(frame, f"WORD: {word.upper()}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(frame, f"{recorded}/{SEQUENCES_PER_WORD} recorded",
                    (w - 220, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 220, 100), 2)

        # ── State machine ────────────────────────────────────────────
        if state == "COUNTDOWN":
            elapsed   = now - countdown_start
            remaining = max(0, COUNTDOWN_SEC - elapsed)
            msg       = f"Get ready... {remaining:.1f}s"
            cv2.putText(frame, msg, (w//2 - 150, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 3)
            if elapsed >= COUNTDOWN_SEC:
                state       = "RECORDING"
                current_seq = []

        elif state == "RECORDING":
            # Red border while recording
            cv2.rectangle(frame, (0, 0), (w-1, h-1), (0, 0, 255), 4)

            progress = len(current_seq) / SEQUENCE_LEN
            bar_w    = int((w - 40) * progress)
            cv2.rectangle(frame, (20, h-20), (w-20, h-8), (40, 40, 40), -1)
            cv2.rectangle(frame, (20, h-20), (20 + bar_w, h-8), (0, 0, 255), -1)

            cv2.putText(frame, f"SIGNING NOW — {len(current_seq)}/{SEQUENCE_LEN}",
                        (w//2 - 160, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

            if hand_data is not None:
                current_seq.append(hand_data)
            else:
                current_seq.append(np.zeros(63, dtype=np.float32))

            if len(current_seq) >= SEQUENCE_LEN:
                seq_array = np.array(current_seq, dtype=np.float32)

                # Check hand was visible for at least half the sequence
                non_zero = np.sum(np.any(seq_array != 0, axis=1))
                if non_zero >= SEQUENCE_LEN // 2:
                    seq_id   = f"{word}_{recorded:04d}"
                    out_path = seq_dir / f"{seq_id}.npy"
                    np.save(str(out_path), seq_array)
                    label_writer.writerow([word, str(out_path)])
                    recorded      += 1
                    seq_in_session+= 1

                    if recorded >= SEQUENCES_PER_WORD:
                        state = "DONE"
                    else:
                        state          = "COUNTDOWN"
                        countdown_start= time.time()
                else:
                    # Hand not visible enough — retry
                    cv2.putText(frame, "Hand not detected enough — retrying",
                                (20, h - 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 100, 255), 1)
                    state          = "COUNTDOWN"
                    countdown_start= time.time()

        elif state == "DONE":
            cv2.putText(frame, f"'{word}' COMPLETE!", (w//2 - 160, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 220, 100), 3)
            cv2.putText(frame, "Returning to menu...", (w//2 - 140, h//2 + 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1)
            cv2.imshow("ASL Sequence Recorder", frame)
            cv2.waitKey(1500)
            break

        cv2.imshow("ASL Sequence Recorder", frame)
        key = cv2.waitKey(frame_delay) & 0xFF
        if key == 27:   # ESC — back to menu
            break

    return recorded - existing_count


def main():
    SEQ_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    label_file_handle = open(LABEL_FILE, "a", newline="")
    label_writer      = csv.writer(label_file_handle)

    counts = load_existing_counts()

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            draw_menu(frame, TARGET_WORDS, counts)
            cv2.imshow("ASL Sequence Recorder", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == 27:   # ESC
                break

            # Number keys 1-9 and 0 (for word 10)
            # Also handle two-digit selection via quick succession
            if ord('1') <= key <= ord('9'):
                idx = key - ord('1')   # 0-indexed
                if idx < len(TARGET_WORDS):
                    word    = TARGET_WORDS[idx]
                    seq_dir = SEQ_DIR / word
                    n = record_word(cap, hands, word,
                                    counts.get(word, 0),
                                    label_writer, seq_dir)
                    counts[word] = counts.get(word, 0) + n
                    label_file_handle.flush()

            # Keys for words 11-20 using q,w,e,r,t,y,u,i,o,p
            word_keys = {
                ord('q'): 10, ord('w'): 11, ord('e'): 12, ord('r'): 13,
                ord('t'): 14, ord('y'): 15, ord('u'): 16, ord('i'): 17,
                ord('o'): 18, ord('p'): 19,
            }
            if key in word_keys:
                idx = word_keys[key]
                if idx < len(TARGET_WORDS):
                    word    = TARGET_WORDS[idx]
                    seq_dir = SEQ_DIR / word
                    n = record_word(cap, hands, word,
                                    counts.get(word, 0),
                                    label_writer, seq_dir)
                    counts[word] = counts.get(word, 0) + n
                    label_file_handle.flush()

    cap.release()
    cv2.destroyAllWindows()
    label_file_handle.close()

    print("\n── Final counts ──")
    for word in TARGET_WORDS:
        count  = counts.get(word, 0)
        status = "✓" if count >= SEQUENCES_PER_WORD else f"⚠ {count}/{SEQUENCES_PER_WORD}"
        print(f"  {status:20s} {word}")

    print("\nNext step: run python train_lstm.py")


if __name__ == "__main__":
    main()