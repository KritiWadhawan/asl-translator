"""
extract_sequences.py — Extract landmark sequences from WLASL videos
--------------------------------------------------------------------
Reads videos from D:/asl_data/videos/<word>/
Runs MediaPipe on each video
Saves 30-frame landmark sequences as numpy arrays

Output:
    D:/asl_data/sequences/<word>/<video_id>.npy   — shape (30, 63)
    D:/asl_data/sequence_labels.csv               — word labels

Usage:
    python extract_sequences.py
"""

import cv2
import mediapipe as mp
import numpy as np
import csv
from pathlib import Path
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────
VIDEO_DIR    = Path("D:/asl_data/videos")
SEQ_DIR      = Path("D:/asl_data/sequences")
LABEL_FILE   = Path("D:/asl_data/sequence_labels.csv")
SEQUENCE_LEN = 30       # frames per sequence
MIN_FRAMES   = 10       # skip video if fewer than this many frames with hands
# ──────────────────────────────────────────────────────────────────────────────

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def extract_landmarks(hand_landmarks) -> np.ndarray:
    """Same normalisation as collect_data.py — wrist at origin, scale invariant."""
    pts = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32
    )
    pts -= pts[0]
    max_dist = np.max(np.linalg.norm(pts, axis=1)) + 1e-6
    pts /= max_dist
    return pts.flatten()  # (63,)


def extract_sequence_from_video(video_path: Path) -> np.ndarray | None:
    """
    Extract a (30, 63) landmark sequence from a video.
    - Samples evenly across the full video duration
    - Returns None if not enough hand frames detected
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    # Read all frames first
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    if len(frames) < 5:
        return None

    # Sample SEQUENCE_LEN frames evenly across the video
    indices = np.linspace(0, len(frames) - 1, SEQUENCE_LEN, dtype=int)
    sampled_frames = [frames[i] for i in indices]

    # Run MediaPipe on each sampled frame
    sequence = []
    with mp_hands.Hands(
        static_image_mode=True,        # static mode for individual frames
        max_num_hands=1,
        min_detection_confidence=0.5,
    ) as hands:
        for frame in sampled_frames:
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            if result.multi_hand_landmarks:
                lm = extract_landmarks(result.multi_hand_landmarks[0])
                sequence.append(lm)
            else:
                # No hand detected — use zeros as placeholder
                sequence.append(np.zeros(63, dtype=np.float32))

    sequence = np.array(sequence, dtype=np.float32)  # (30, 63)

    # Check enough frames actually had hands
    non_zero = np.sum(np.any(sequence != 0, axis=1))
    if non_zero < MIN_FRAMES:
        return None

    # Fill zero frames with nearest neighbour interpolation
    # so we don't feed the model random zeros
    for i in range(len(sequence)):
        if not np.any(sequence[i]):
            # Find nearest non-zero frame
            for offset in range(1, len(sequence)):
                if i - offset >= 0 and np.any(sequence[i - offset]):
                    sequence[i] = sequence[i - offset]
                    break
                if i + offset < len(sequence) and np.any(sequence[i + offset]):
                    sequence[i] = sequence[i + offset]
                    break

    return sequence


def main():
    SEQ_DIR.mkdir(parents=True, exist_ok=True)

    word_dirs = sorted([d for d in VIDEO_DIR.iterdir() if d.is_dir()])
    print(f"Found {len(word_dirs)} word folders")
    print(f"Extracting {SEQUENCE_LEN}-frame sequences...\n")

    label_rows  = []
    total_ok    = 0
    total_fail  = 0
    word_counts = {}

    for word_dir in word_dirs:
        word     = word_dir.name
        out_dir  = SEQ_DIR / word
        out_dir.mkdir(parents=True, exist_ok=True)

        videos   = list(word_dir.glob("*.mp4"))
        word_ok  = 0
        word_fail= 0

        for video_path in tqdm(videos, desc=f"{word:12s}", leave=False):
            out_path = out_dir / (video_path.stem + ".npy")

            # Skip if already extracted
            if out_path.exists():
                label_rows.append([word, str(out_path)])
                word_ok += 1
                continue

            seq = extract_sequence_from_video(video_path)

            if seq is not None:
                np.save(str(out_path), seq)
                label_rows.append([word, str(out_path)])
                word_ok  += 1
                total_ok += 1
            else:
                word_fail  += 1
                total_fail += 1

        word_counts[word] = word_ok
        status = "✓" if word_ok >= 5 else "⚠ LOW"
        print(f"  {status}  {word:12s} {word_ok} sequences  ({word_fail} failed)")

    # Save labels CSV
    with open(LABEL_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(label_rows)

    print(f"\n{'='*50}")
    print(f"Extraction complete!")
    print(f"  Successful sequences : {total_ok}")
    print(f"  Failed/skipped       : {total_fail}")
    print(f"  Label file saved     : {LABEL_FILE}")
    print(f"\nPer-word summary:")
    for word, count in word_counts.items():
        bar = "█" * count
        print(f"  {word:12s} {bar} {count}")

    low = [w for w, c in word_counts.items() if c < 5]
    if low:
        print(f"\n⚠ Very low sequences for: {low}")
        print("  Consider dropping these words or recording yourself.")
    else:
        print(f"\nAll words have enough sequences.")

    print(f"\nNext step: run python train_lstm.py")


if __name__ == "__main__":
    main()