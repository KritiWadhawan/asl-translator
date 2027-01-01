"""
download_wlasl.py — Downloads WLASL videos for target words
------------------------------------------------------------
Reads WLASL_v0.3.json from D:/asl_data/
Downloads videos only for our 20 target words
Saves to D:/asl_data/videos/<word>/<video_id>.mp4

Usage:
    python download_wlasl.py
"""

import json
import os
import time
import requests
from pathlib import Path
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────
WLASL_JSON   = Path("D:/asl_data/WLASL_v0.3.json")
VIDEO_DIR    = Path("D:/asl_data/videos")
MAX_VIDEOS_PER_WORD = 30   # download up to 30 clips per word

TARGET_WORDS = [
    "hello", "thank you", "please", "sorry", "yes", "no",
    "help", "good", "morning", "name", "nice", "meet",
    "you", "me", "want", "more", "water", "food", "stop", "again"
]
# ──────────────────────────────────────────────────────────────────────────────

def download_video(url: str, out_path: Path) -> bool:
    """Download a single video file, returns True on success."""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, headers=headers, timeout=15, stream=True)
        if r.status_code != 200:
            return False
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        # Verify file is not empty
        if out_path.stat().st_size < 10000:  # less than 10KB = bad
            out_path.unlink()
            return False
        return True
    except Exception:
        return False


def main():
    if not WLASL_JSON.exists():
        print(f"[ERROR] WLASL JSON not found at {WLASL_JSON}")
        print("Make sure you downloaded it to D:/asl_data/WLASL_v0.3.json")
        return

    print(f"Loading WLASL metadata...")
    with open(WLASL_JSON) as f:
        data = json.load(f)

    print(f"  {len(data)} total words in dataset")
    print(f"  Targeting {len(TARGET_WORDS)} words: {TARGET_WORDS}\n")

    # Build lookup: word → list of video entries
    word_lookup = {}
    for entry in data:
        word = entry["gloss"].lower()
        if word in TARGET_WORDS:
            word_lookup[word] = entry.get("instances", [])

    # Check which target words were found
    found = list(word_lookup.keys())
    missing = [w for w in TARGET_WORDS if w not in found]
    print(f"Found in dataset: {found}")
    if missing:
        print(f"NOT found (will skip): {missing}\n")

    # Download
    total_downloaded = 0
    total_failed = 0
    summary = {}

    for word in found:
        instances = word_lookup[word][:MAX_VIDEOS_PER_WORD]
        word_dir  = VIDEO_DIR / word
        word_dir.mkdir(parents=True, exist_ok=True)

        # Skip already downloaded
        existing = list(word_dir.glob("*.mp4"))
        if len(existing) >= len(instances):
            print(f"  [{word}] already downloaded ({len(existing)} videos) — skipping")
            summary[word] = len(existing)
            continue

        print(f"  [{word}] downloading {len(instances)} videos...")
        word_count = 0

        for inst in tqdm(instances, desc=f"  {word}", leave=False):
            video_id  = inst.get("video_id", "unknown")
            url       = inst.get("url", "")
            out_path  = word_dir / f"{video_id}.mp4"

            if out_path.exists():
                word_count += 1
                continue

            if not url:
                total_failed += 1
                continue

            success = download_video(url, out_path)
            if success:
                word_count += 1
                total_downloaded += 1
            else:
                total_failed += 1

            time.sleep(0.2)  # be polite to servers

        summary[word] = word_count
        print(f"  [{word}] ✓ {word_count} videos saved")

    print(f"\n{'='*50}")
    print(f"Download complete!")
    print(f"  Successfully downloaded: {total_downloaded} new videos")
    print(f"  Failed/skipped: {total_failed}")
    print(f"\nPer-word summary:")
    for word, count in summary.items():
        status = "✓" if count >= 10 else "⚠ LOW"
        print(f"  {status}  {word}: {count} videos")

    low_words = [w for w, c in summary.items() if c < 10]
    if low_words:
        print(f"\n⚠ These words have fewer than 10 videos: {low_words}")
        print("  They may have lower accuracy. Consider recording yourself for these.")

    print(f"\nNext step: run python extract_sequences.py")


if __name__ == "__main__":
    main()