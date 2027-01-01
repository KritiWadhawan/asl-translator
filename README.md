# ASL Real-Time Translator

Real-time American Sign Language alphabet recognition with live captions.
MediaPipe extracts hand landmarks → PyTorch MLP classifies signs →
OSC broadcasts to TouchDesigner for caption rendering.

## Status

- **Letters: working.** All 26 letters, with a trained model included in `models/`.
- **Words: in progress.** The LSTM code is here (`collect_sequences.py`, `train_lstm.py`, `inference_words.py`), but there is no trained word model yet. It needs more recordings.

## Results

| Check (letters) | Accuracy |
|---|---|
| Random 15% of samples held out | 99.9% |
| Whole 20% stretches of each recording held out (three splits) | 98.4% to 99.5% |

The second row is the fairer one, because neighbouring webcam frames are almost identical. It comes from retraining the same network for 25 epochs per split. All recordings were made on one webcam, and the model has not been tested on other people's hands. J and Z involve motion, and are treated as still poses here.

```
asl_translator/
├── collect_data.py          ← Step 1: record training data
├── train.py                 ← Step 2: train the model
├── inference.py             ← Step 3: run live translator
├── TOUCHDESIGNER_SETUP.md   ← Step 4: wire up TD visuals
├── requirements.txt
├── data/                    ← created by collect_data.py
│   ├── landmarks.csv
│   └── labels.csv
└── models/                  ← created by train.py
    ├── asl_mlp.pt
    ├── label_map.json
    └── train_metrics.png    ← also created by train.py
```

---

## Setup

```bash
# 1. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Step 1 — Collect training data

```bash
python collect_data.py
```

- A webcam window opens.
- Press **A–Z** to start recording 200 samples for that letter.
- A 2-second countdown lets you settle into the pose.
- A green progress bar fills as samples are captured.
- **Aim for all 26 letters** — ~5200 samples total, takes ~15–20 minutes.

**Tips for better data:**
- Vary your hand distance from the camera
- Slightly vary your wrist rotation — the model will be more robust
- Good lighting matters; avoid strong backlight
- Do letters J and Z last — they involve motion (we handle them as static
  mid-sign poses for now; Phase 2 will use LSTM for motion signs)

---

## Step 2 — Train

```bash
python train.py
```

- Trains a 3-layer MLP for 60 epochs with cosine LR scheduling.
- Saves the best checkpoint as TorchScript (`models/asl_mlp.pt`).
- Saves `models/train_metrics.png` showing loss/accuracy curves.
- Expect ~95%+ val accuracy with clean data.

Training takes under 2 minutes on CPU, under 30s on GPU.

---

## Step 3 — Run the translator

```bash
# With TouchDesigner receiving on port 9000 (default):
python inference.py

# Standalone mode (no OSC, just OpenCV window):
python inference.py --no-osc

# Custom OSC target:
python inference.py --host 192.168.1.10 --port 8000
```

**In-window controls:**
| Key | Action |
|-----|--------|
| `SPACE` | Commit word to sentence, add space |
| `BACKSPACE` | Delete last character from word |
| `C` | Clear sentence buffer |
| `Q` | Quit |

---

## Step 4 — TouchDesigner

See `TOUCHDESIGNER_SETUP.md` for the full wiring guide.

OSC messages sent per frame:
| Address | Type | Description |
|---------|------|-------------|
| `/asl/letter` | string | Current predicted letter (e.g. `"A"`) |
| `/asl/conf`   | float  | Confidence 0.0–1.0 |
| `/asl/word`   | string | Accumulated word buffer |
| `/asl/active` | int    | 1 = hand detected, 0 = no hand |

---

## Architecture

```
Webcam (OpenCV)
    │  30fps frames
    ▼
MediaPipe Hands
    │  21 landmarks × (x, y, z)
    │  Normalised: wrist at origin, scale-invariant
    ▼
PyTorch MLP  [63 → 256 → 256 → 128 → N_classes]
    │  Softmax probabilities
    │  Majority-voted over 6 frames
    │  Debounced: stable for 0.6s before appending to word
    ▼
OSC UDP (python-osc)  →  TouchDesigner port 9000
```

---

## Phase 2 — Coming next

The next steps are:

1. **LSTM / Transformer** over a sliding window of frames — handles motion
   signs like J, Z, "hello", "thank you", "yes", "no".
2. **Word-level vocabulary** — train on the WLASL dataset (2000 common signs).
3. **Sentence smoothing** — language model post-processing to resolve ambiguous
   letter sequences into plausible words.

---

## Troubleshooting

**MediaPipe not detecting hand**: Check lighting; ensure hand is clearly visible.
**Low accuracy**: Collect more varied samples; check that normalisation is
consistent between collect_data.py and inference.py (it is — both use the same
function).  
**OSC not arriving in TD**: Make sure TD's OSC In CHOP is set to port 9000
and Active is ON. Check firewall if running across machines.