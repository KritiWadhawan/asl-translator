"""
train_lstm.py — ASL Word Sequence Classifier
---------------------------------------------
Trains a 2-layer LSTM on 30-frame landmark sequences produced by
extract_sequences.py (WLASL) and collect_sequences.py (your own webcam).

Both CSVs are merged. Words with too few samples are dropped.
Per-sequence augmentation: rotation, scale, jitter, temporal dropout.

Usage:
    python train_lstm.py

Output:
    models/asl_lstm.pt              — TorchScript model (used by inference_words.py)
    models/word_label_map.json      — {int_index: word} mapping
    models/train_metrics_lstm.png   — loss/accuracy curves
"""

import csv
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split

# ── Config ────────────────────────────────────────────────────────────────────
WLASL_LABELS  = Path("D:/asl_data/sequence_labels.csv")
USER_LABELS   = Path("D:/asl_data/my_sequence_labels.csv")
MODEL_DIR     = Path("models")

SEQUENCE_LEN  = 30
INPUT_DIM     = 63
HIDDEN_DIM    = 128
NUM_LAYERS    = 2
DROPOUT       = 0.3

BATCH_SIZE    = 32
EPOCHS        = 80
LR            = 1e-3
VAL_SPLIT     = 0.15
SEED          = 42

MIN_PER_WORD  = 3       # drop words below this many sequences
USER_WEIGHT   = 3       # upsample user recordings (more relevant to inference)

DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
# ──────────────────────────────────────────────────────────────────────────────

MODEL_DIR.mkdir(exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


# ── Dataset ───────────────────────────────────────────────────────────────────

def load_label_rows(path: Path, weight: int = 1) -> list[tuple[str, Path]]:
    rows = []
    if not path.exists():
        return rows
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row or len(row) < 2:
                continue
            word, seq_path = row[0].strip(), Path(row[1].strip())
            if not seq_path.exists():
                continue
            for _ in range(weight):
                rows.append((word, seq_path))
    return rows


class SequenceDataset(Dataset):
    def __init__(self, rows: list[tuple[str, Path]], label_map: dict[str, int],
                 augment: bool = False):
        self.rows      = rows
        self.label_map = label_map
        self.augment   = augment

    def __len__(self):
        return len(self.rows)

    def _augment_sequence(self, seq: np.ndarray) -> np.ndarray:
        # seq: (T, 63) → reshape to (T, 21, 3)
        T = seq.shape[0]
        pts = seq.reshape(T, 21, 3)

        # One global rotation per sequence (don't twist between frames)
        angle = random.uniform(-25, 25) * np.pi / 180
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot_z = np.array([
            [cos_a, -sin_a, 0],
            [sin_a,  cos_a, 0],
            [0,      0,     1]
        ], dtype=np.float32)

        tilt_y = random.uniform(-15, 15) * np.pi / 180
        cos_y, sin_y = np.cos(tilt_y), np.sin(tilt_y)
        rot_y = np.array([
            [ cos_y, 0, sin_y],
            [ 0,     1, 0    ],
            [-sin_y, 0, cos_y]
        ], dtype=np.float32)

        pts = pts @ rot_z.T @ rot_y.T

        # Per-sequence scale
        pts *= random.uniform(0.85, 1.15)

        # Small per-frame jitter
        pts += np.random.normal(0, 0.01, pts.shape).astype(np.float32)

        # Temporal dropout: zero out a few random frames (simulate dropped detection)
        if random.random() < 0.5:
            n_drop = random.randint(1, 3)
            drop_idx = random.sample(range(T), n_drop)
            pts[drop_idx] = 0.0

        # Temporal jitter: small time shift via interpolation
        if random.random() < 0.3:
            shift = random.choice([-2, -1, 1, 2])
            pts = np.roll(pts, shift, axis=0)
            if shift > 0:
                pts[:shift] = pts[shift]
            else:
                pts[shift:] = pts[shift - 1]

        return pts.reshape(T, INPUT_DIM).astype(np.float32)

    def __getitem__(self, idx):
        word, path = self.rows[idx]
        seq = np.load(str(path)).astype(np.float32)

        if seq.shape != (SEQUENCE_LEN, INPUT_DIM):
            # Resample to fixed length if shape mismatch
            if seq.ndim == 2 and seq.shape[1] == INPUT_DIM:
                idxs = np.linspace(0, seq.shape[0] - 1, SEQUENCE_LEN, dtype=int)
                seq  = seq[idxs]
            else:
                seq = np.zeros((SEQUENCE_LEN, INPUT_DIM), dtype=np.float32)

        if self.augment:
            seq = self._augment_sequence(seq)

        return torch.from_numpy(seq), self.label_map[word]


# ── Model ─────────────────────────────────────────────────────────────────────

class ASLLstm(nn.Module):
    """
    LSTM over 30-frame landmark sequences.
    Input:  (batch, 30, 63)
    Output: (batch, num_classes)
    """
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int,
                 num_classes: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size  = input_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        # Use the last timestep's hidden state
        last = out[:, -1, :]
        return self.head(last)


# ── Training loop ─────────────────────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(X)
        loss   = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct    += (logits.argmax(1) == y).sum().item()
        total      += len(y)
    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        loss   = criterion(logits, y)
        total_loss += loss.item() * len(y)
        correct    += (logits.argmax(1) == y).sum().item()
        total      += len(y)
    return total_loss / total, correct / total


def plot_metrics(train_losses, val_losses, train_accs, val_accs, out_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(train_losses) + 1)

    ax1.plot(epochs, train_losses, label="Train")
    ax1.plot(epochs, val_losses,   label="Val")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, train_accs, label="Train")
    ax2.plot(epochs, val_accs,   label="Val")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"  Metrics plot saved → {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Loading sequence labels …")
    print(f"  WLASL : {WLASL_LABELS}")
    print(f"  User  : {USER_LABELS}  (weight ×{USER_WEIGHT})")

    rows  = load_label_rows(WLASL_LABELS, weight=1)
    rows += load_label_rows(USER_LABELS,  weight=USER_WEIGHT)

    if not rows:
        print("[ERROR] No sequences found. Run extract_sequences.py and/or "
              "collect_sequences.py first.")
        return

    # Count per word, drop low-count words
    word_counts: dict[str, int] = {}
    for word, _ in rows:
        word_counts[word] = word_counts.get(word, 0) + 1

    kept_words = [w for w, c in word_counts.items() if c >= MIN_PER_WORD]
    dropped    = [w for w, c in word_counts.items() if c <  MIN_PER_WORD]

    if dropped:
        print(f"\n  Dropping words with < {MIN_PER_WORD} samples:")
        for w in dropped:
            print(f"    ⚠  {w} ({word_counts[w]} samples)")

    rows = [r for r in rows if r[0] in kept_words]
    kept_words.sort()

    label_map     = {w: i for i, w in enumerate(kept_words)}
    inv_label_map = {i: w for w, i in label_map.items()}

    print(f"\n  Final dataset:")
    print(f"    {len(rows)} samples (incl. weighted)")
    print(f"    {len(kept_words)} classes")
    for w in kept_words:
        n = sum(1 for r in rows if r[0] == w)
        print(f"      {w:14s} {n:4d}")
    print(f"  Device: {DEVICE}")

    # Save label map
    with open(MODEL_DIR / "word_label_map.json", "w") as f:
        json.dump({str(i): w for i, w in inv_label_map.items()}, f, indent=2)

    # Split
    val_size   = max(1, int(len(rows) * VAL_SPLIT))
    train_size = len(rows) - val_size
    train_idx, val_idx = random_split(
        range(len(rows)), [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    train_rows = [rows[i] for i in train_idx.indices]
    val_rows   = [rows[i] for i in val_idx.indices]

    train_ds = SequenceDataset(train_rows, label_map, augment=True)
    val_ds   = SequenceDataset(val_rows,   label_map, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model     = ASLLstm(INPUT_DIM, HIDDEN_DIM, NUM_LAYERS,
                        len(kept_words), DROPOUT).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []
    best_val_acc = 0.0
    best_state   = None
    t0 = time.time()

    print(f"\nTraining for {EPOCHS} epochs …")
    for epoch in range(1, EPOCHS + 1):
        tl, ta = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        vl, va = eval_epoch(model,  val_loader,   criterion, DEVICE)
        scheduler.step()

        train_losses.append(tl);  val_losses.append(vl)
        train_accs.append(ta);    val_accs.append(va)

        if va > best_val_acc:
            best_val_acc = va
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1:
            lr_now = scheduler.get_last_lr()[0]
            print(f"  Epoch {epoch:3d}/{EPOCHS}  "
                  f"loss {tl:.4f}/{vl:.4f}  "
                  f"acc {ta:.3f}/{va:.3f}  "
                  f"lr {lr_now:.5f}")

    elapsed = time.time() - t0
    print(f"\nTraining complete in {elapsed:.1f}s")
    print(f"Best val accuracy: {best_val_acc:.4f} ({best_val_acc*100:.1f}%)")

    # Save best model as TorchScript
    model.load_state_dict(best_state)
    model.eval().to("cpu")

    dummy = torch.zeros(1, SEQUENCE_LEN, INPUT_DIM)
    scripted = torch.jit.trace(model, dummy)
    scripted.save(str(MODEL_DIR / "asl_lstm.pt"))
    print(f"  TorchScript model saved → {MODEL_DIR / 'asl_lstm.pt'}")

    plot_metrics(train_losses, val_losses, train_accs, val_accs,
                 MODEL_DIR / "train_metrics_lstm.png")

    print("\nDone! Next step: run python inference_words.py")


if __name__ == "__main__":
    main()
