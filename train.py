"""
train.py — ASL Alphabet Classifier Training
--------------------------------------------
Trains a 3-layer MLP on hand landmark CSVs produced by collect_data.py.

Usage:
    python train.py

Output:
    models/asl_mlp.pt          — TorchScript model (used by inference.py)
    models/label_map.json      — {int_index: letter} mapping
    models/train_metrics.png   — loss/accuracy curves
"""

import json
import time
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("data")
MODEL_DIR  = Path("models")
BATCH_SIZE = 64
EPOCHS     = 60
LR         = 1e-3
VAL_SPLIT  = 0.15
DROPOUT    = 0.3
SEED       = 42
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
# ──────────────────────────────────────────────────────────────────────────────

MODEL_DIR.mkdir(exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)


# ── Dataset ───────────────────────────────────────────────────────────────────

class LandmarkDataset(Dataset):
    def __init__(self, landmark_path: Path, label_path: Path, augment=False):
        X_raw = np.loadtxt(landmark_path, delimiter=",", dtype=np.float32)
        labels_raw = np.loadtxt(label_path, delimiter=",", dtype=str)

        unique_labels = sorted(set(labels_raw.tolist()))
        self.label_map = {lbl: i for i, lbl in enumerate(unique_labels)}
        self.inv_label_map = {i: lbl for lbl, i in self.label_map.items()}

        self.X = torch.tensor(X_raw)
        self.y = torch.tensor([self.label_map[l] for l in labels_raw], dtype=torch.long)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def augment_landmarks(self, pts: np.ndarray) -> np.ndarray:
        pts = pts.reshape(21, 3)

        # Random in-plane rotation ±35 degrees
        angle = random.uniform(-35, 35) * np.pi / 180
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot_z = np.array([
            [cos_a, -sin_a, 0],
            [sin_a,  cos_a, 0],
            [0,      0,     1]
        ], dtype=np.float32)

        # Random tilt ±20 degrees on X axis (forward/back tilt)
        tilt_x = random.uniform(-20, 20) * np.pi / 180
        cos_x, sin_x = np.cos(tilt_x), np.sin(tilt_x)
        rot_x = np.array([
            [1, 0,      0     ],
            [0, cos_x, -sin_x ],
            [0, sin_x,  cos_x ]
        ], dtype=np.float32)

        # Random tilt ±20 degrees on Y axis (left/right tilt)
        tilt_y = random.uniform(-20, 20) * np.pi / 180
        cos_y, sin_y = np.cos(tilt_y), np.sin(tilt_y)
        rot_y = np.array([
            [ cos_y, 0, sin_y],
            [ 0,     1, 0    ],
            [-sin_y, 0, cos_y]
        ], dtype=np.float32)

        # Apply rotations
        pts = pts @ rot_z.T @ rot_x.T @ rot_y.T

        # Random scale ±15%
        pts *= random.uniform(0.85, 1.15)

        # Small position jitter
        pts += np.random.normal(0, 0.015, pts.shape).astype(np.float32)

        return pts.flatten().astype(np.float32)

    def __getitem__(self, idx):
        x = self.X[idx].numpy().copy()
        if self.augment:
            x = self.augment_landmarks(x)
        return torch.tensor(x), self.y[idx]

    @property
    def num_classes(self):
        return len(self.label_map)

    @property
    def input_dim(self):
        return self.X.shape[1]


# ── Model ─────────────────────────────────────────────────────────────────────

class ASLNet(nn.Module):
    """
    3-layer MLP with BatchNorm + Dropout.
    Input:  (batch, 63)  — 21 landmarks × 3
    Output: (batch, num_classes)
    """
    def __init__(self, input_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout / 2),

            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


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
    lm_path  = DATA_DIR / "landmarks.csv"
    lbl_path = DATA_DIR / "labels.csv"

    if not lm_path.exists() or not lbl_path.exists():
        print("[ERROR] No data found. Run collect_data.py first.")
        return

    print(f"Loading dataset from {DATA_DIR} …")

    # Load without augmentation first to get metadata + val set
    base_dataset = LandmarkDataset(lm_path, lbl_path, augment=False)
    print(f"  {len(base_dataset)} samples  |  {base_dataset.num_classes} classes  |  device: {DEVICE}")
    print(f"  Classes: {list(base_dataset.label_map.keys())}")

    # Save label map
    with open(MODEL_DIR / "label_map.json", "w") as f:
        json.dump(base_dataset.inv_label_map, f, indent=2)

    # Split indices
    val_size   = int(len(base_dataset) * VAL_SPLIT)
    train_size = len(base_dataset) - val_size
    train_indices, val_indices = random_split(
        range(len(base_dataset)), [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    # Training dataset WITH augmentation
    aug_dataset = LandmarkDataset(lm_path, lbl_path, augment=True)
    train_ds = torch.utils.data.Subset(aug_dataset, train_indices.indices)

    # Validation dataset WITHOUT augmentation (clean evaluation)
    val_ds = torch.utils.data.Subset(base_dataset, val_indices.indices)

    # Use base_dataset for model config
    dataset = base_dataset

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model     = ASLNet(dataset.input_dim, dataset.num_classes, DROPOUT).to(DEVICE)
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

    dummy = torch.zeros(1, dataset.input_dim)
    scripted = torch.jit.trace(model, dummy)
    scripted.save(str(MODEL_DIR / "asl_mlp.pt"))
    print(f"  TorchScript model saved → {MODEL_DIR / 'asl_mlp.pt'}")

    plot_metrics(train_losses, val_losses, train_accs, val_accs,
                 MODEL_DIR / "train_metrics.png")

    print("\nDone! Next step: run inference.py")


if __name__ == "__main__":
    main()