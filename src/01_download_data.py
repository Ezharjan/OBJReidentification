#!/usr/bin/env python3
"""
STEP 3: Download datasets with 3-tier fallback system.

Tiers:
1. MOT17 with multiple mirrors
2. MOT20 alternative mirrors
3. Generate synthetic multi-camera data locally (always succeeds)
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import shutil
import logging
import traceback
from pathlib import Path
from typing import Tuple
from datetime import datetime
import time
import random
import zipfile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm.auto import tqdm as tqdm_auto

try:
    import cv2
    import numpy as np
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
MIN_DISK_SPACE_GB = 2
MAX_RETRIES = 3

DATA_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("download")
logger.setLevel(logging.DEBUG)

_fh = logging.FileHandler(LOGS_DIR / "01_download.log", mode="a")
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


def check_disk_space(min_gb=MIN_DISK_SPACE_GB):
    avail = shutil.disk_usage(DATA_DIR).free / (1024 ** 3)
    logger.info(f"Available disk space: {avail:.2f} GB")
    if avail < min_gb:
        logger.error(f"Need {min_gb}GB, have {avail:.2f}GB")
        return False
    return True


def create_session():
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.5,
                  status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["HEAD", "GET", "OPTIONS"])
    a = HTTPAdapter(max_retries=retry)
    s.mount("http://", a)
    s.mount("https://", a)
    return s


def download_file(url, dest, max_retries=MAX_RETRIES):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024 * 1024:
        logger.info(f"Already exists: {dest.name} ({dest.stat().st_size} bytes)")
        return True

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Downloading {url} (attempt {attempt}/{max_retries})")
            sess = create_session()
            resp = sess.get(url, stream=True, timeout=(120, 300))
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            with open(dest, "wb") as f:
                with tqdm_auto(total=total, unit="B", unit_scale=True,
                               desc=dest.name, leave=True) as pbar:
                    for chunk in resp.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            if dest.stat().st_size > 1024 * 1024:
                logger.info(f"Downloaded {dest.name} ({dest.stat().st_size} bytes)")
                return True
            else:
                logger.warning(f"File too small ({dest.stat().st_size} bytes)")
                dest.unlink()
        except Exception as e:
            logger.warning(f"Attempt {attempt} failed: {e}")
            if dest.exists():
                dest.unlink()
            if attempt < max_retries:
                w = 2 ** (attempt - 1)
                logger.info(f"Retrying in {w}s...")
                time.sleep(w)

    logger.error(f"Failed after {max_retries} attempts: {url}")
    return False


def extract_zip(archive, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    try:
        logger.info(f"Extracting: {archive}")
        with zipfile.ZipFile(str(archive), "r") as zf:
            for member in tqdm_auto(zf.namelist(), desc="Extracting"):
                zf.extract(member, dest)
        return True
    except Exception as e:
        logger.error(f"Extraction failed: {e}")
        return False


# ====== TIER 1: MOT17 ======

def download_mot17() -> Tuple[bool, str]:
    name = "MOT17"
    log_progress(f"[TIER 1] Attempting MOT17 download")
    if not check_disk_space(3):
        return False, name

    mirrors = [
        "https://omnomnom.vision.rwth-aachen.de/data/MOT17.zip",
        "https://motchallenge.net/data/MOT17.zip",
    ]

    dataset_dir = DATA_DIR / name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dataset_dir / "MOT17.zip"

    for url in mirrors:
        logger.info(f"Trying mirror: {url}")
        if download_file(url, zip_path):
            if extract_zip(zip_path, dataset_dir):
                log_progress(f"[TIER 1] SUCCESS: Downloaded MOT17 from {url}")
                return True, name
            else:
                logger.warning("Extraction failed, trying next mirror")
                if zip_path.exists():
                    zip_path.unlink()

    log_progress("[TIER 1] FAILED: All MOT17 mirrors exhausted")
    return False, name


# ====== TIER 2: MOT20 ======

def download_mot20() -> Tuple[bool, str]:
    name = "MOT20"
    log_progress(f"[TIER 2] Attempting MOT20 download")
    if not check_disk_space(3):
        return False, name

    mirrors = [
        "https://omnomnom.vision.rwth-aachen.de/data/MOT20.zip",
        "https://motchallenge.net/data/MOT20.zip",
    ]

    dataset_dir = DATA_DIR / name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dataset_dir / "MOT20.zip"

    for url in mirrors:
        logger.info(f"Trying mirror: {url}")
        if download_file(url, zip_path):
            if extract_zip(zip_path, dataset_dir):
                log_progress(f"[TIER 2] SUCCESS: Downloaded MOT20 from {url}")
                return True, name
            else:
                logger.warning("Extraction failed, trying next mirror")
                if zip_path.exists():
                    zip_path.unlink()

    log_progress("[TIER 2] FAILED: All MOT20 mirrors exhausted")
    return False, name


# ====== TIER 3: SYNTHETIC ======

def generate_synthetic() -> Tuple[bool, str]:
    name = "Synthetic"
    log_progress("[TIER 3] Generating synthetic multi-camera dataset")
    logger.info(f"Dataset: {name} (local generation, no internet)")

    if not check_disk_space(1):
        return False, name

    try:
        num_cameras = 4
        num_frames = 300
        W, H = 640, 480

        colors = [(255,0,0),(0,255,0),(0,0,255),(255,255,0),(255,0,255)]

        dataset_dir = DATA_DIR / name
        dataset_dir.mkdir(parents=True, exist_ok=True)

        # IDs 1-3 appear in ALL cameras (cross-camera), 10+ are camera-specific
        cam_ids = {}
        for c in range(num_cameras):
            ids = [1, 2, 3]
            if c < 2:
                ids.append(10 + c)
            cam_ids[c] = ids

        for cam in range(num_cameras):
            logger.info(f"Generating camera {cam}...")
            cam_dir = dataset_dir / f"cam_{cam}"
            img_dir = cam_dir / "img1"
            gt_dir = cam_dir / "gt"
            img_dir.mkdir(parents=True, exist_ok=True)
            gt_dir.mkdir(parents=True, exist_ok=True)

            gt_lines = []
            pids = cam_ids[cam]

            # Init tracks
            tracks = {}
            for pid in pids:
                tracks[pid] = {
                    "x": float(random.randint(50, W - 100)),
                    "y": float(random.randint(50, H - 100)),
                    "vx": random.uniform(-2, 2),
                    "vy": random.uniform(-1.5, 1.5),
                    "w": random.randint(40, 80),
                    "h": random.randint(80, 150),
                    "color": colors[(pid - 1) % len(colors)],
                    "start": random.randint(1, 50),
                }

            for fid in range(1, num_frames + 1):
                img = None
                if HAS_OPENCV:
                    img = np.ones((H, W, 3), dtype=np.uint8) * 200

                for pid, t in tracks.items():
                    if fid < t["start"]:
                        continue

                    t["x"] += t["vx"] + random.uniform(-0.5, 0.5)
                    t["y"] += t["vy"] + random.uniform(-0.5, 0.5)

                    if t["x"] < 0 or t["x"] + t["w"] > W:
                        t["vx"] *= -1
                    if t["y"] < 0 or t["y"] + t["h"] > H:
                        t["vy"] *= -1

                    t["x"] = max(0, min(W - t["w"], t["x"]))
                    t["y"] = max(0, min(H - t["h"], t["y"]))

                    ix, iy = int(t["x"]), int(t["y"])

                    if img is not None:
                        cv2.rectangle(img, (ix, iy),
                                      (ix + t["w"], iy + t["h"]),
                                      t["color"], -1)
                        cv2.putText(img, f"ID{pid}", (ix+5, iy+20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

                    gt_lines.append(
                        f"{fid},{pid},{ix},{iy},{t['w']},{t['h']},1,1,1"
                    )

                fname = str(fid).zfill(6) + ".png"
                fpath = img_dir / fname
                if img is not None:
                    cv2.imwrite(str(fpath), img)
                else:
                    with open(fpath, "w") as ff:
                        ff.write(f"frame {fid}\n")

            with open(gt_dir / "gt.txt", "w") as ff:
                ff.write("\n".join(gt_lines) + "\n")

            logger.info(f"  Camera {cam}: {num_frames} frames, {len(pids)} IDs")

        info = dataset_dir / "DATASET_INFO.txt"
        with open(info, "w") as f:
            f.write(f"Synthetic dataset: {num_cameras} cameras, {num_frames} frames\n")
            f.write("Cross-camera IDs: 1, 2, 3\n")

        log_progress("[TIER 3] SUCCESS: Generated synthetic dataset")
        return True, name

    except Exception as e:
        logger.error(f"Synthetic generation failed: {e}")
        logger.debug(traceback.format_exc())
        log_progress(f"[TIER 3] FAILED: {e}")
        return False, name


# ====== MAIN ======

def main():
    log_progress("=" * 70)
    log_progress("CROSS-CAMERA REID - DATA DOWNLOAD")
    log_progress("=" * 70)

    logger.info("Starting 3-tier download fallback")
    logger.info(f"Project root: {PROJECT_ROOT}")
    logger.info(f"Data dir: {DATA_DIR}")

    success = False
    dataset_used = None

    # Tier 1
    logger.info("\n" + "=" * 70)
    logger.info("TIER 1: MOT17")
    logger.info("=" * 70)
    success, dataset_used = download_mot17()

    if not success:
        logger.info("\n" + "=" * 70)
        logger.info("TIER 2: MOT20")
        logger.info("=" * 70)
        success, dataset_used = download_mot20()

    if not success:
        logger.info("\n" + "=" * 70)
        logger.info("TIER 3: Synthetic (local)")
        logger.info("=" * 70)
        success, dataset_used = generate_synthetic()

    logger.info("\n" + "=" * 70)
    logger.info("DOWNLOAD SUMMARY")
    logger.info("=" * 70)

    if success and dataset_used:
        marker = DATA_DIR / "DATASET_USED.txt"
        with open(marker, "w") as f:
            f.write(f"{dataset_used}\n")
            f.write(f"Downloaded: {datetime.now().isoformat()}\n")
        logger.info(f"Dataset ready: {dataset_used}")
        log_progress(f"[COMPLETE] Dataset ready: {dataset_used}")
        return 0
    else:
        logger.error("ALL TIERS FAILED")
        log_progress("[FAILED] All download tiers exhausted")
        return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        logger.warning("Interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        logger.debug(traceback.format_exc())
        sys.exit(1)
