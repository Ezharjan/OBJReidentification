#!/usr/bin/env python3
"""
STEP 4: Prepare Data - Cross-Camera Re-Identification Pipeline

Reads data/DATASET_USED.txt to determine which dataset was downloaded,
then converts it into the canonical per-camera format:
  data/processed/camera_NN/frames/NNNNNN.jpg
  data/processed/camera_NN/gt.txt  (MOT format)
  data/processed/meta.json

Supports: MOT17, MOT20, Synthetic, EPFL, WildTrack
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import json
import logging
import traceback
import shutil
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
LOGS_DIR = PROJECT_ROOT / "logs"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("prepare")
logger.setLevel(logging.DEBUG)
_fh = logging.FileHandler(LOGS_DIR / "02_prepare.log", mode="a")
_fh.setLevel(logging.DEBUG)
_ch = logging.StreamHandler(sys.stdout)
_ch.setLevel(logging.INFO)
_fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                         datefmt="%Y-%m-%d %H:%M:%S")
_fh.setFormatter(_fmt)
_ch.setFormatter(_fmt)
logger.addHandler(_fh)
logger.addHandler(_ch)

PROGRESS_LOG = PROJECT_ROOT / "PROGRESS.log"


def log_progress(msg):
    ts = datetime.now().isoformat()
    with open(PROGRESS_LOG, "a") as f:
        f.write(f"[{ts}] {msg}\n")
    logger.info(msg)


def read_dataset_config():
    """Read which dataset was downloaded from data/DATASET_USED.txt."""
    dataset_file = DATA_DIR / "DATASET_USED.txt"
    if not dataset_file.exists():
        raise FileNotFoundError(
            f"Dataset marker not found: {dataset_file}. Run 01_download_data.py first."
        )
    name = dataset_file.read_text().splitlines()[0].strip()
    logger.info(f"Dataset from marker file: {name}")
    return name


# ============================================================================
# MOT-STYLE DATASET PROCESSING (MOT17, MOT20)
# ============================================================================

def find_mot_sequence_dir(dataset_dir, seq_prefix):
    """
    Find MOT sequence directory handling nested structures.
    MOT17.zip extracts to MOT17/train/MOT17-02-FRCNN/ etc.
    """
    # Direct match
    direct = dataset_dir / seq_prefix
    if direct.is_dir() and (direct / "img1").exists():
        return direct

    # Recursive search for prefix match with img1
    for candidate in dataset_dir.rglob(f"{seq_prefix}*"):
        if candidate.is_dir() and (candidate / "img1").exists():
            return candidate

    # Broader search
    for candidate in dataset_dir.rglob("*"):
        if candidate.is_dir() and seq_prefix in candidate.name and (candidate / "img1").exists():
            return candidate

    return None


def process_mot_dataset(dataset_dir, sequence_map, label):
    """Process MOT-style dataset into canonical format."""
    log_progress(f"Processing {label} dataset from {dataset_dir}")

    meta = {}

    for seq_prefix, camera_name in sequence_map.items():
        seq_dir = find_mot_sequence_dir(dataset_dir, seq_prefix)

        if seq_dir is None:
            logger.warning(f"Sequence not found: {seq_prefix}")
            continue

        logger.info(f"Processing {seq_prefix} -> {camera_name} (from {seq_dir})")

        cam_dir = PROCESSED_DIR / camera_name
        cam_dir.mkdir(parents=True, exist_ok=True)
        frames_dir = cam_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        # Copy GT
        gt_src = seq_dir / "gt" / "gt.txt"
        gt_dst = cam_dir / "gt.txt"
        if gt_src.exists():
            shutil.copy2(gt_src, gt_dst)
            logger.info(f"  Copied GT: {gt_dst}")
        else:
            logger.warning(f"  GT not found: {gt_src}")
            continue

        # Copy frames from img1/
        img_dir = seq_dir / "img1"
        if not img_dir.exists():
            logger.warning(f"  No img1 dir: {img_dir}")
            continue

        frame_files = sorted([f for f in img_dir.iterdir() if f.suffix in [".jpg", ".png"]])
        for idx, src in enumerate(frame_files):
            dst = frames_dir / f"{idx:06d}.jpg"
            img = cv2.imread(str(src))
            if img is not None:
                cv2.imwrite(str(dst), img)

        num_frames = len(frame_files)
        logger.info(f"  Copied {num_frames} frames")

        # Get resolution
        if frame_files:
            sample = cv2.imread(str(frame_files[0]))
            if sample is not None:
                h, w = sample.shape[:2]
            else:
                w, h = 1920, 1080
        else:
            w, h = 1920, 1080

        # Count tracks
        tracks = set()
        if gt_dst.exists():
            with open(gt_dst) as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) >= 2:
                        tracks.add(int(parts[1]))

        meta[camera_name] = {
            "fps": 25, "resolution": [w, h],
            "num_frames": num_frames, "num_tracks": len(tracks),
        }

    meta_file = PROCESSED_DIR / "meta.json"
    with open(meta_file, "w") as f:
        json.dump(meta, f, indent=2)

    log_progress(f"{label} processing complete. Metadata: {meta_file}")


def process_mot17_dataset(dataset_dir):
    seq_map = {
        "MOT17-02": "camera_01", "MOT17-04": "camera_02",
        "MOT17-05": "camera_03", "MOT17-09": "camera_04",
    }
    process_mot_dataset(dataset_dir, seq_map, "MOT17")


def process_mot20_dataset(dataset_dir):
    seq_map = {
        "MOT20-01": "camera_01", "MOT20-02": "camera_02",
        "MOT20-03": "camera_03",
    }
    process_mot_dataset(dataset_dir, seq_map, "MOT20")


# ============================================================================
# SYNTHETIC DATASET PROCESSING
# ============================================================================

def process_synthetic_dataset(dataset_dir):
    """Process locally generated synthetic dataset (cam_N/img1 + cam_N/gt/gt.txt)."""
    log_progress("Processing Synthetic dataset...")

    meta = {}
    cam_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir() and d.name.startswith("cam_")])

    if not cam_dirs:
        raise FileNotFoundError(f"No cam_* directories in {dataset_dir}")

    for cam_dir in cam_dirs:
        cam_num = int(cam_dir.name.split("_")[1])
        camera_name = f"camera_{cam_num:02d}"
        logger.info(f"Processing {cam_dir.name} -> {camera_name}")

        out_dir = PROCESSED_DIR / camera_name
        out_dir.mkdir(parents=True, exist_ok=True)
        frames_out = out_dir / "frames"
        frames_out.mkdir(parents=True, exist_ok=True)

        # Copy frames
        img_dir = cam_dir / "img1"
        num_frames = 0
        if img_dir.exists():
            frame_files = sorted([f for f in img_dir.iterdir() if f.suffix in [".png", ".jpg"]])
            for idx, src in enumerate(frame_files):
                shutil.copy2(src, frames_out / f"{idx:06d}{src.suffix}")
            num_frames = len(frame_files)
            logger.info(f"  Copied {num_frames} frames")

        # Copy GT
        gt_src = cam_dir / "gt" / "gt.txt"
        gt_dst = out_dir / "gt.txt"
        tracks = set()
        if gt_src.exists():
            shutil.copy2(gt_src, gt_dst)
            with open(gt_dst) as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) >= 2:
                        tracks.add(int(parts[1]))

        meta[camera_name] = {
            "fps": 25, "resolution": [640, 480],
            "num_frames": num_frames, "num_tracks": len(tracks),
        }

    meta_file = PROCESSED_DIR / "meta.json"
    with open(meta_file, "w") as f:
        json.dump(meta, f, indent=2)

    log_progress(f"Synthetic processing complete. Metadata: {meta_file}")


# ============================================================================
# SANITY CHECK
# ============================================================================

def sanity_check():
    """Verify processed data structure and draw GT overlay on frame 100."""
    log_progress("Running sanity check...")

    cam_dirs = sorted([d for d in PROCESSED_DIR.iterdir() if d.is_dir() and d.name.startswith("camera_")])
    if not cam_dirs:
        logger.warning("No camera directories found in processed data!")
        return

    for cam_dir in cam_dirs:
        frames_dir = cam_dir / "frames"
        gt_file = cam_dir / "gt.txt"

        if not frames_dir.exists() or not gt_file.exists():
            logger.warning(f"Skipping {cam_dir.name}: missing frames or GT")
            continue

        frame_files = sorted(list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.png")))
        logger.info(f"Sanity check for {cam_dir.name}: {len(frame_files)} frames, GT exists")

        # Draw GT on frame 100 (or last frame)
        target_idx = min(100, len(frame_files) - 1) if frame_files else -1
        if target_idx < 0:
            continue

        frame = cv2.imread(str(frame_files[target_idx]))
        if frame is None:
            continue

        # Parse GT for this frame
        with open(gt_file) as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) >= 6:
                    fid = int(parts[0])
                    if fid == target_idx + 1:  # MOT is 1-indexed
                        tid = int(parts[1])
                        x, y, w, h = int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        cv2.putText(frame, f"ID{tid}", (x, y - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        sanity_path = cam_dir / "sanity_check.jpg"
        cv2.imwrite(str(sanity_path), frame)
        logger.info(f"  Sanity image saved: {sanity_path}")

    log_progress("Sanity check complete")


# ============================================================================
# MAIN
# ============================================================================

def main():
    try:
        log_progress("=" * 60)
        log_progress("STEP 4: Data Preparation - Starting")
        log_progress("=" * 60)

        dataset_name = read_dataset_config()

        if PROCESSED_DIR.exists():
            shutil.rmtree(PROCESSED_DIR)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

        dataset_upper = dataset_name.upper()

        def find_dir(keyword):
            direct = DATA_DIR / dataset_name
            if direct.exists():
                return direct
            for c in DATA_DIR.iterdir():
                if c.is_dir() and keyword in c.name.lower():
                    return c
            return direct

        if "MOT20" in dataset_upper:
            process_mot20_dataset(find_dir("mot20"))
        elif "MOT17" in dataset_upper:
            process_mot17_dataset(find_dir("mot17"))
        elif "SYNTHETIC" in dataset_upper:
            process_synthetic_dataset(find_dir("synthetic"))
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        sanity_check()

        log_progress("=" * 60)
        log_progress("STEP 4: Data Preparation - COMPLETED")
        log_progress("=" * 60)
        return 0

    except Exception as e:
        logger.error(f"Data preparation FAILED: {e}")
        traceback.print_exc()
        log_progress(f"STEP 4: FAILED - {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
