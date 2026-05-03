#!/usr/bin/env python3
"""
STEP 0 + STEP 5: Cross-Camera Re-Identification Pipeline Setup

Pre-flight checks, CUDA validation, model weight downloads.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import subprocess
import logging
import json
import shutil
import time
import traceback
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple, Dict, Any
import platform

import torch
import torch.cuda

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
PROGRESS_LOG = PROJECT_ROOT / "PROGRESS.log"

LOGS_DIR.mkdir(exist_ok=True)
WEIGHTS_DIR.mkdir(exist_ok=True)

LOG_FILE = LOGS_DIR / "00_setup.log"
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

fh = logging.FileHandler(LOG_FILE)
fh.setLevel(logging.DEBUG)
ch = logging.StreamHandler()
ch.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                              datefmt="%Y-%m-%d %H:%M:%S")
fh.setFormatter(formatter)
ch.setFormatter(formatter)
logger.addHandler(fh)
logger.addHandler(ch)

MAX_RETRIES = 3
INITIAL_BACKOFF = 2


def log_progress(step, status):
    try:
        with open(PROGRESS_LOG, "a") as f:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"[{ts}] {step}: {status}\n")
    except Exception:
        pass


def run_command(cmd, description, max_retries=MAX_RETRIES, check=True):
    for attempt in range(max_retries):
        try:
            logger.info(f"[{attempt+1}/{max_retries}] {description}")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if result.returncode != 0 and check:
                if attempt < max_retries - 1:
                    wait = INITIAL_BACKOFF * (2 ** attempt)
                    logger.warning(f"Failed, retrying in {wait}s...")
                    time.sleep(wait)
                    continue
                logger.error(f"Failed after {max_retries} attempts: {description}")
            return result.returncode, result.stdout, result.stderr
        except subprocess.TimeoutExpired:
            logger.error(f"Timeout: {description}")
            if attempt < max_retries - 1:
                time.sleep(INITIAL_BACKOFF * (2 ** attempt))
            else:
                raise
        except Exception as e:
            logger.error(f"Error: {e}")
            if attempt < max_retries - 1:
                time.sleep(INITIAL_BACKOFF * (2 ** attempt))
            else:
                raise
    return 1, "", "Max retries exceeded"


def get_cuda_info():
    info = {
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "device_name": None,
        "device_capability": None,
        "total_memory_gb": None,
    }
    if info["cuda_available"] and info["device_count"] > 0:
        try:
            idx = torch.cuda.current_device()
            info["device_name"] = torch.cuda.get_device_name(idx)
            props = torch.cuda.get_device_properties(idx)
            info["device_capability"] = (props.major, props.minor)
            info["total_memory_gb"] = props.total_memory / (1024 ** 3)
        except Exception as e:
            logger.error(f"CUDA info error: {e}")
    return info


# ====== STEP 0: PRE-FLIGHT ======

def step0_preflight():
    logger.info("=" * 80)
    logger.info("STEP 0: PRE-FLIGHT CHECKS")
    logger.info("=" * 80)
    log_progress("STEP0", "Starting")

    try:
        logger.info(f"Python: {sys.version}")
        logger.info(f"Platform: {platform.platform()}")
        logger.info(f"PyTorch: {torch.__version__}")
        logger.info(f"CUDA available: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            info = get_cuda_info()
            logger.info(f"GPU: {info['device_name']}")
            logger.info(f"Capability: {info['device_capability']}")
            logger.info(f"VRAM: {info['total_memory_gb']:.2f} GB")

            rc, out, _ = run_command(["nvidia-smi"], "nvidia-smi", max_retries=1, check=False)
            if rc == 0:
                logger.info(out)
        else:
            logger.warning("CUDA not available")

        free_gb = shutil.disk_usage(PROJECT_ROOT).free / (1024**3)
        logger.info(f"Free disk: {free_gb:.2f} GB")

        log_progress("STEP0", "PASSED")
        return True

    except Exception as e:
        logger.error(f"Pre-flight failed: {e}")
        log_progress("STEP0", f"FAILED: {e}")
        return False


# ====== STEP 1: CUDA FIX ======

def step1_cuda_fix():
    logger.info("=" * 80)
    logger.info("STEP 1: CUDA FIX DECISION TREE")
    logger.info("=" * 80)
    log_progress("STEP1", "Starting")

    try:
        info = get_cuda_info()
        if info["cuda_available"]:
            logger.info(f"CUDA OK: {info['device_name']}")
            log_progress("STEP1", "No fix needed")
            return True

        logger.warning("CUDA not available, attempting PyTorch reinstall with cu128...")
        rc, _, _ = run_command(
            [sys.executable, "-m", "pip", "install", "--upgrade",
             "torch", "torchvision", "torchaudio",
             "--index-url", "https://download.pytorch.org/whl/cu128"],
            "pip install torch cu128", max_retries=2)

        if rc == 0:
            import importlib
            importlib.reload(torch)
            importlib.reload(torch.cuda)
            if torch.cuda.is_available():
                logger.info("CUDA restored after reinstall")
                log_progress("STEP1", "Fixed")
                return True

        logger.warning("CUDA fix unsuccessful (pipeline will use CPU)")
        log_progress("STEP1", "Could not fix CUDA")
        return True  # Non-fatal

    except Exception as e:
        logger.error(f"CUDA fix error: {e}")
        log_progress("STEP1", f"FAILED: {e}")
        return True  # Non-fatal


# ====== STEP 5: MODEL WEIGHTS ======

def download_yolov8x():
    logger.info("--- Downloading YOLOv8x ---")
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8x.pt")

        # Search cache locations (Windows + Unix)
        search_dirs = [
            Path.home() / ".cache", Path.home() / "AppData" / "Roaming",
            Path.home() / ".ultralytics", Path(".")
        ]
        for d in search_dirs:
            if d.exists():
                for pt in d.rglob("yolov8x.pt"):
                    dst = WEIGHTS_DIR / "yolov8x.pt"
                    shutil.copy2(pt, dst)
                    logger.info(f"YOLOv8x ready: {dst}")
                    return True

        logger.warning("YOLOv8x cache not found (model loaded in memory OK)")
        return True

    except ImportError:
        logger.warning("ultralytics not installed, installing...")
        rc, _, _ = run_command([sys.executable, "-m", "pip", "install", "ultralytics"],
                               "pip install ultralytics")
        if rc == 0:
            return download_yolov8x()
        return False
    except Exception as e:
        logger.error(f"YOLOv8x download failed: {e}")
        return False


def download_osnet():
    logger.info("--- Downloading OSNet ---")

    # Check if weights already exist
    dst = WEIGHTS_DIR / "osnet_x1_0_msmt17.pt"
    if dst.exists():
        logger.info(f"OSNet already present: {dst}")
        return True

    # Search common cache locations
    search_dirs = [
        Path.home() / ".cache", Path.home() / "AppData" / "Roaming",
        Path.home() / ".boxmot", WEIGHTS_DIR
    ]
    for d in search_dirs:
        if d.exists():
            for pt in d.rglob("osnet_x1_0_msmt17*.pt"):
                if pt != dst:
                    shutil.copy2(pt, dst)
                logger.info(f"OSNet ready: {dst}")
                return True

    # Try boxmot download (non-recursive, single attempt)
    try:
        import boxmot
        logger.info(f"boxmot version: {getattr(boxmot, '__version__', 'unknown')}")
        # Try the current API first
        try:
            from boxmot.utils.checks import TestResources
            TestResources()
        except (ImportError, AttributeError):
            logger.info("boxmot.utils.checks.TestResources not available, trying alternative...")
            # Try downloading OSNet weights via URL directly
            try:
                import urllib.request
                url = "https://drive.google.com/uc?id=1Kkx2zW89jq_NETu4u42CFZTMVD5Hwm6s"
                logger.info(f"Attempting direct OSNet download...")
                urllib.request.urlretrieve(url, str(dst))
                if dst.exists() and dst.stat().st_size > 1_000_000:
                    logger.info(f"OSNet downloaded: {dst}")
                    return True
                else:
                    dst.unlink(missing_ok=True)
                    logger.warning("Direct download produced invalid file")
            except Exception as dl_err:
                logger.warning(f"Direct download failed: {dl_err}")
    except ImportError:
        logger.warning("boxmot not installed - installing once...")
        rc, _, _ = run_command([sys.executable, "-m", "pip", "install", "boxmot"],
                               "pip install boxmot", max_retries=1)
        if rc == 0:
            logger.info("boxmot installed, but skipping OSNet download (non-critical)")

    logger.warning("OSNet weights not found (non-critical, will download on first use)")
    return True


def step5_download_models():
    logger.info("=" * 80)
    logger.info("STEP 5: DOWNLOAD MODEL WEIGHTS")
    logger.info("=" * 80)
    log_progress("STEP5", "Starting")

    ok = True
    if not download_yolov8x():
        ok = False
    download_osnet()  # Non-critical

    status = "Done" if ok else "Partial"
    log_progress("STEP5", status)
    return ok


# ====== STEP 6: BACKENDS ======

def step6_backends():
    logger.info("=" * 80)
    logger.info("STEP 6: CONFIGURE BACKENDS")
    logger.info("=" * 80)
    log_progress("STEP6", "Starting")

    try:
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            logger.info("cudnn.benchmark = True")
        else:
            logger.info("CPU mode")
        log_progress("STEP6", "Done")
        return True
    except Exception as e:
        logger.error(f"Backend config failed: {e}")
        log_progress("STEP6", f"FAILED: {e}")
        return False


# ====== MAIN ======

def main():
    logger.info("=" * 80)
    logger.info("CROSS-CAMERA RE-ID PIPELINE SETUP")
    logger.info("=" * 80)
    logger.info(f"Project: {PROJECT_ROOT}")
    logger.info(f"Platform: {platform.platform()}")
    log_progress("SETUP", "Started")

    results = {}
    results["preflight"] = step0_preflight()
    results["cuda_fix"] = step1_cuda_fix()
    results["models"] = step5_download_models()
    results["backends"] = step6_backends()

    # Create directories
    for d in ["data/raw", "data/processed", "outputs/cache", "outputs/videos",
              "outputs/figs", "outputs/eval", "metadata", "report", "config"]:
        (PROJECT_ROOT / d).mkdir(parents=True, exist_ok=True)

    # Save system info
    sysinfo = {
        "python": sys.version, "platform": platform.platform(),
        "torch": torch.__version__, "cuda": torch.cuda.is_available(),
        "project_root": str(PROJECT_ROOT), "timestamp": datetime.now().isoformat(),
        "results": {k: v for k, v in results.items()},
    }
    if torch.cuda.is_available():
        ci = get_cuda_info()
        sysinfo["gpu"] = ci["device_name"]
        sysinfo["cuda_version"] = torch.version.cuda
        sysinfo["vram_gb"] = ci["total_memory_gb"]

    with open(LOGS_DIR / "system_info.json", "w") as f:
        json.dump(sysinfo, f, indent=2, default=str)

    # Summary
    logger.info("=" * 80)
    logger.info("SETUP SUMMARY")
    for k, v in results.items():
        logger.info(f"  {k}: {'PASS' if v else 'FAIL'}")

    ok = results["preflight"]  # Only preflight is truly fatal
    if ok:
        logger.info("SETUP COMPLETED SUCCESSFULLY")
        log_progress("SETUP", "Completed successfully")
    else:
        logger.error("SETUP COMPLETED WITH ERRORS")
        log_progress("SETUP", "Completed with errors")

    return ok


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
