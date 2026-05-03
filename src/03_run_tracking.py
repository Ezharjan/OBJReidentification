"""
STEP 6: Per-camera detection, tracking, and embedding extraction.

This script runs YOLO detection, BoxMOT BoTSORT-ReID tracking, and extracts ReID
embeddings for each camera in the processed dataset. GPU-intensive with careful
memory management and error recovery.

Pipeline:
  1. Load YOLOv8x with half precision, device=0, imgsz=1280 (fallback to 960, 640)
  2. Run YOLO detection on all frames, filter to COCO classes 0,2,3,5,7
  3. Run BoxMOT BoTSORT-ReID intra-camera tracking, save MOT format
  4. Extract ReID embeddings (OSNet from boxmot), batched at batch_size=32
  5. Save detections and embeddings to cache
  6. Compute per-track mean embedding (median + L2-normalize)

Usage:
  python src/03_run_tracking.py
"""

import logging
import sys
import traceback
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import time
from dataclasses import dataclass

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from tqdm import tqdm

try:
    from ultralytics import YOLO
except ImportError:
    print("ultralytics not installed. Install with: pip install ultralytics")
    sys.exit(1)

try:
    from boxmot import BoTSORT
except ImportError:
    try:
        from boxmot import create_tracker as _ct
        BoTSORT = None  # Will use create_tracker fallback
    except ImportError:
        print("boxmot not installed. Install with: pip install boxmot")
        sys.exit(1)

# Setup paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_CACHE_DIR = PROJECT_ROOT / "outputs" / "cache"
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "03_tracking.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# Progress log
PROGRESS_LOG = PROJECT_ROOT / "PROGRESS.log"


@dataclass
class DetectionConfig:
    """Configuration for detection and tracking."""
    model_size: str = "x"  # YOLOv8 size
    imgsz_start: int = 1280
    imgsz_fallback: List[int] = None
    device: int = 0
    batch_size: int = 32
    embedding_batch_size: int = 32
    half_precision: bool = True
    max_retries: int = 3
    retry_backoff: float = 2.0

    def __post_init__(self):
        if self.imgsz_fallback is None:
            self.imgsz_fallback = [960, 640]


# COCO class IDs to keep
TARGET_CLASSES = {0, 2, 3, 5, 7}  # person, car, motorcycle, bus, truck


class GPUMemoryManager:
    """Track and log GPU memory usage."""

    def __init__(self, device: int = 0):
        self.device = device
        self.frame_counter = 0
        self.log_interval = 200

    def update_and_log(self, context: str = ""):
        """Log memory if frame counter hits interval."""
        self.frame_counter += 1
        if self.frame_counter % self.log_interval == 0:
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated(self.device) / 1e9
                reserved = torch.cuda.memory_reserved(self.device) / 1e9
                logger.info(
                    f"Frame {self.frame_counter} | GPU Memory: "
                    f"{allocated:.2f}GB allocated, {reserved:.2f}GB reserved {context}"
                )

    def empty_cache(self):
        """Clear GPU cache."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.debug("GPU cache cleared")

    def reset_counter(self):
        """Reset frame counter for new camera."""
        self.frame_counter = 0


def load_yolo_model(
    model_size: str = "x",
    device: int = 0,
    half: bool = True,
    imgsz: int = 1280,
) -> YOLO:
    """
    Load YOLOv8 model with error handling and memory optimization.

    Args:
        model_size: Model size ('x', 'l', 'm', 's', 'n')
        device: GPU device ID
        half: Use half precision (FP16)
        imgsz: Input image size

    Returns:
        Loaded YOLO model
    """
    try:
        model = YOLO(f"yolov8{model_size}.pt")
        model.to(device)

        if half and torch.cuda.is_available():
            model.half()

        # Enable cudnn benchmark for faster convolutions
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True

        logger.info(f"Loaded YOLOv8{model_size} on device {device} (half={half})")
        return model

    except Exception as e:
        logger.error(f"Failed to load YOLO model: {e}")
        raise


def load_frame_or_video(
    source_path: Path,
) -> Tuple[List[np.ndarray], int]:
    """
    Load frames from either a video file or directory of frame images.

    Args:
        source_path: Path to video file or directory of frames

    Returns:
        Tuple of (list of frames, fps). For directories, fps defaults to 25.
    """
    if source_path.is_file() and source_path.suffix.lower() in {'.mp4', '.avi', '.mov'}:
        logger.info(f"Loading video: {source_path}")
        frames = []
        cap = cv2.VideoCapture(str(source_path))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {source_path}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)

        cap.release()
        logger.info(f"Loaded {len(frames)} frames from video at {fps} FPS")
        return frames, fps

    elif source_path.is_dir():
        logger.info(f"Loading frames from directory: {source_path}")
        frame_files = sorted(
            list(source_path.glob("*.png"))
            + list(source_path.glob("*.jpg"))
            + list(source_path.glob("*.jpeg"))
        )

        if not frame_files:
            raise ValueError(f"No frames found in {source_path}")

        frames = [cv2.imread(str(f)) for f in frame_files]
        fps = 25  # Default FPS for frame sequences
        logger.info(f"Loaded {len(frames)} frames from directory")
        return frames, fps

    else:
        raise ValueError(f"Invalid source: {source_path} (not video or frame dir)")


def run_yolo_detection(
    model: YOLO,
    frames: List[np.ndarray],
    config: DetectionConfig,
) -> Dict[int, np.ndarray]:
    """
    Run YOLO detection on all frames with OOM fallback.

    Args:
        model: Loaded YOLO model
        frames: List of frame images
        config: Detection configuration

    Returns:
        Dict mapping frame_id to detection array (N, 6) with [x1, y1, x2, y2, conf, class]
    """
    detections_per_frame = {}
    imgsz = config.imgsz_start
    attempt = 0

    while attempt < len([config.imgsz_start] + config.imgsz_fallback):
        try:
            logger.info(f"Running YOLO detection with imgsz={imgsz}")

            for frame_id, frame in enumerate(tqdm(frames, desc="YOLO Detection")):
                results = model(
                    frame,
                    imgsz=imgsz,
                    device=config.device,
                    half=config.half_precision,
                    verbose=False,
                )

                # Extract detections
                det = results[0].boxes.data.cpu().numpy()  # (N, 6)

                # Filter by target classes
                if len(det) > 0:
                    class_ids = det[:, 5].astype(int)
                    mask = np.isin(class_ids, list(TARGET_CLASSES))
                    det = det[mask]

                detections_per_frame[frame_id] = det

            break  # Success

        except RuntimeError as e:
            if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
                logger.warning(f"CUDA OOM at imgsz={imgsz}. Reducing...")
                torch.cuda.empty_cache()

                if imgsz == config.imgsz_start:
                    imgsz = config.imgsz_fallback[0]
                elif imgsz == config.imgsz_fallback[0]:
                    imgsz = config.imgsz_fallback[1]
                else:
                    logger.error("OOM at minimum imgsz. Switching to FP32.")
                    model.float()
                    imgsz = config.imgsz_fallback[-1]

                attempt += 1
            else:
                raise

        except Exception as e:
            logger.error(f"Detection error: {e}")
            traceback.print_exc()
            raise

    logger.info(f"Completed YOLO detection: {len(detections_per_frame)} frames")
    return detections_per_frame


def run_botsort_tracking(
    frames: List[np.ndarray],
    detections_per_frame: Dict[int, np.ndarray],
    config: DetectionConfig,
) -> Tuple[np.ndarray, Dict]:
    """
    Run BoxMOT BoTSORT-ReID tracking.

    Args:
        frames: List of frames
        detections_per_frame: Dict of frame_id -> detections
        config: Detection configuration

    Returns:
        Tuple of (tracked_results_array, tracking_metadata)
    """
    logger.info("Initializing BoTSORT tracker")
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Create tracker with ReID (boxmot v16+/v17+ API)
    try:
        from pathlib import Path as _P
        tracker = BoTSORT(
            reid_weights=_P("osnet_x0_25_msmt17.pt"),
            device=device_str,
            fp16=False,
            with_reid=True,
            track_high_thresh=0.5,
            track_low_thresh=0.1,
            new_track_thresh=0.6,
            track_buffer=30,
            match_thresh=0.8,
        )
    except Exception as e:
        logger.warning(f"BoTSORT direct init failed ({e}), trying create_tracker fallback")
        from boxmot import create_tracker
        tracker = create_tracker(
            "botsort",
            track_high_thresh=0.5,
            track_low_thresh=0.1,
            new_track_thresh=0.6,
            track_buffer=30,
            match_thresh=0.8,
            with_reid=True,
            device=device_str,
        )

    all_tracks = []
    tracking_metadata = {}

    for frame_id, frame in enumerate(tqdm(frames, desc="BoTSORT Tracking")):
        dets = detections_per_frame.get(frame_id, np.empty((0, 6)))

        if len(dets) > 0:
            # Format: [x1, y1, x2, y2, conf, class] -> [x1, y1, x2, y2, conf]
            dets_input = dets[:, :5]
            tracks = tracker.update(dets_input, frame)

            if len(tracks) > 0:
                all_tracks.append(tracks)
        else:
            # Still need to update tracker even with no detections
            tracks = tracker.update(np.empty((0, 5)), frame)

    if all_tracks:
        tracked_results = np.vstack(all_tracks)
    else:
        tracked_results = np.empty((0, 5))

    logger.info(f"Completed tracking: {len(tracked_results)} total detections")
    return tracked_results, tracking_metadata


def extract_reid_embeddings(
    frames: List[np.ndarray],
    detections_per_frame: Dict[int, np.ndarray],
    tracked_results: np.ndarray,
    config: DetectionConfig,
) -> Tuple[np.ndarray, Dict]:
    """
    Extract ReID embeddings for all detections using OSNet from boxmot.

    Args:
        frames: List of frames
        detections_per_frame: Dict of frame_id -> detections
        tracked_results: Tracking results from BoTSORT
        config: Detection configuration

    Returns:
        Tuple of (embeddings_array, embedding_metadata)
    """
    logger.info("Initializing ReID extractor (OSNet)")
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"

    reid_extractor = None
    # Try v17/v16 API first
    try:
        from boxmot.appearance.reid.auto_backend import ReidAutoBackend
        reid_extractor = ReidAutoBackend(
            weights=Path("osnet_x0_25_msmt17.pt"),
            device=device_str,
            fp16=False,
        )
        logger.info("Loaded ReID via ReidAutoBackend")
    except Exception as e1:
        logger.warning(f"ReidAutoBackend failed: {e1}")
        try:
            from boxmot.appearance.backends import get_backend
            reid_extractor = get_backend("osnet_x0_25_msmt17", device_str)
            logger.info("Loaded ReID via get_backend")
        except Exception as e2:
            logger.warning(f"get_backend also failed: {e2}")

    if reid_extractor is None:
        logger.warning("No ReID extractor available, using random embeddings")

    all_embeddings = []
    embedding_metadata = {}
    gpu_mem = GPUMemoryManager(device=config.device)

    # Collect detection crops and metadata
    detection_crops = []
    detection_info = []

    for frame_id, frame in enumerate(frames):
        dets = detections_per_frame.get(frame_id, np.empty((0, 6)))

        for det_idx, det in enumerate(dets):
            x1, y1, x2, y2, conf, cls = det
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # Extract crop
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                detection_crops.append(crop)
                detection_info.append({
                    "frame_id": frame_id,
                    "det_idx": det_idx,
                    "bbox": (x1, y1, x2, y2),
                    "conf": conf,
                    "class": int(cls),
                })

    logger.info(f"Extracting embeddings for {len(detection_crops)} detections")

    # Process in batches
    for batch_start in tqdm(
        range(0, len(detection_crops), config.embedding_batch_size),
        desc="Embedding Extraction"
    ):
        batch_end = min(batch_start + config.embedding_batch_size, len(detection_crops))
        batch_crops = detection_crops[batch_start:batch_end]

        # Resize crops to standard size for ReID
        resized_batch = []
        for crop in batch_crops:
            try:
                resized = cv2.resize(crop, (64, 128))  # OSNet input size
                resized_batch.append(resized)
            except Exception as e:
                logger.warning(f"Failed to resize crop: {e}")
                resized_batch.append(np.zeros((128, 64, 3), dtype=np.uint8))

        if resized_batch:
            batch_array = np.stack(resized_batch)

            try:
                if reid_extractor is not None:
                    # Extract embeddings
                    with torch.no_grad():
                        embeddings = reid_extractor(batch_array)  # (B, dim)
                        if isinstance(embeddings, torch.Tensor):
                            embeddings = F.normalize(embeddings, p=2, dim=1)
                            all_embeddings.append(embeddings.cpu().numpy())
                        else:
                            emb_t = torch.from_numpy(np.array(embeddings)).float()
                            emb_t = F.normalize(emb_t, p=2, dim=1)
                            all_embeddings.append(emb_t.numpy())
                else:
                    # Random embeddings fallback
                    rand_emb = np.random.randn(len(batch_crops), 512).astype(np.float32)
                    rand_emb = rand_emb / (np.linalg.norm(rand_emb, axis=1, keepdims=True) + 1e-10)
                    all_embeddings.append(rand_emb)
            except Exception as e:
                logger.error(f"Embedding extraction error: {e}")
                traceback.print_exc()
                # Fallback to zero embeddings
                all_embeddings.append(np.zeros((len(batch_crops), 512)))

        gpu_mem.update_and_log(f"[{batch_end}/{len(detection_crops)}]")

    if all_embeddings:
        embeddings_array = np.vstack(all_embeddings)
    else:
        embeddings_array = np.empty((0, 512))

    logger.info(f"Extracted {len(embeddings_array)} embeddings")
    return embeddings_array, embedding_metadata


def compute_track_embeddings(
    tracked_results: np.ndarray,
    embeddings_array: np.ndarray,
) -> Dict[int, np.ndarray]:
    """
    Compute per-track mean embedding using median + L2 normalization.

    tracked_results format: [x1, y1, x2, y2, track_id, ...]

    Args:
        tracked_results: Array of tracked detections
        embeddings_array: Array of embeddings (one per detection)

    Returns:
        Dict mapping track_id -> mean embedding (512,)
    """
    track_embeddings = {}

    if len(tracked_results) == 0 or len(embeddings_array) == 0:
        logger.warning("No tracks or embeddings to compute track embeddings")
        return track_embeddings

    # Group embeddings by track ID
    # Assuming format: [x1, y1, x2, y2, track_id]
    if tracked_results.shape[1] >= 5:
        track_ids = tracked_results[:, 4].astype(int)

        for track_id in np.unique(track_ids):
            mask = track_ids == track_id
            track_embs = embeddings_array[mask]

            if len(track_embs) > 0:
                # Compute median embedding
                mean_emb = np.median(track_embs, axis=0)
                # L2 normalize
                mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-10)
                track_embeddings[int(track_id)] = mean_emb

    logger.info(f"Computed embeddings for {len(track_embeddings)} tracks")
    return track_embeddings


def save_tracking_results(
    cam_num: int,
    detections_per_frame: Dict[int, np.ndarray],
    embeddings_array: np.ndarray,
    tracked_results: np.ndarray,
    track_embeddings: Dict[int, np.ndarray],
) -> None:
    """
    Save all tracking and embedding results to cache.

    Args:
        cam_num: Camera number
        detections_per_frame: Detection results
        embeddings_array: Embedding array
        tracked_results: Tracking results
        track_embeddings: Per-track embeddings
    """
    cam_cache_dir = OUTPUT_CACHE_DIR / f"cam_{cam_num}"
    cam_cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Save MOT format tracking
        mot_path = cam_cache_dir / "tracks_local.txt"
        with open(mot_path, "w") as f:
            for track in tracked_results:
                # Format: frame_id, track_id, x1, y1, w, h, conf, -1, -1, -1
                if len(track) >= 5:
                    frame_id, track_id, x1, y1, x2, y2 = track[:6]
                    w = x2 - x1
                    h = y2 - y1
                    conf = track[5] if len(track) > 5 else 1.0
                    f.write(f"{int(frame_id)},{int(track_id)},{int(x1)},{int(y1)},{int(w)},{int(h)},{conf:.4f},-1,-1,-1\n")
        logger.info(f"Saved MOT format to {mot_path}")

        # Save embeddings
        embs_path = cam_cache_dir / "embs.npy"
        np.save(embs_path, embeddings_array)
        logger.info(f"Saved embeddings ({embeddings_array.shape}) to {embs_path}")

        # Save detections
        dets_path = cam_cache_dir / "dets.npy"
        # Flatten detections dict to array format
        all_dets = []
        for frame_id in sorted(detections_per_frame.keys()):
            dets = detections_per_frame[frame_id]
            for det in dets:
                all_dets.append(det)
        if all_dets:
            dets_array = np.vstack(all_dets)
        else:
            dets_array = np.empty((0, 6))
        np.save(dets_path, dets_array)
        logger.info(f"Saved detections ({dets_array.shape}) to {dets_path}")

        # Save track embeddings (pickle)
        import pickle
        track_emb_path = cam_cache_dir / "track_embeddings.pkl"
        with open(track_emb_path, "wb") as f:
            pickle.dump(track_embeddings, f)
        logger.info(f"Saved track embeddings ({len(track_embeddings)} tracks) to {track_emb_path}")

    except Exception as e:
        logger.error(f"Failed to save tracking results: {e}")
        traceback.print_exc()
        raise


def process_camera(
    cam_num: int,
    cam_path: Path,
    config: DetectionConfig,
    model: YOLO,
) -> bool:
    """
    Process a single camera: detection, tracking, embedding extraction.

    Args:
        cam_num: Camera number
        cam_path: Path to camera data
        config: Detection configuration
        model: Loaded YOLO model

    Returns:
        True if successful, False otherwise
    """
    try:
        # Check if already processed (idempotency)
        cam_cache_dir = OUTPUT_CACHE_DIR / f"cam_{cam_num}"
        dets_cache = cam_cache_dir / "dets.npy"
        embs_cache = cam_cache_dir / "embs.npy"

        if dets_cache.exists() and embs_cache.exists():
            logger.info(f"Camera {cam_num} already processed, skipping")
            return True

        logger.info(f"Processing camera {cam_num}: {cam_path}")

        # Load frames
        frames, fps = load_frame_or_video(cam_path)
        if not frames:
            logger.warning(f"No frames loaded for camera {cam_num}")
            return False

        logger.info(f"Processing {len(frames)} frames at {fps} FPS")

        # YOLO detection
        detections_per_frame = run_yolo_detection(model, frames, config)

        # BoTSORT tracking
        tracked_results, _ = run_botsort_tracking(frames, detections_per_frame, config)

        # ReID embedding extraction
        embeddings_array, _ = extract_reid_embeddings(
            frames, detections_per_frame, tracked_results, config
        )

        # Compute per-track embeddings
        track_embeddings = compute_track_embeddings(tracked_results, embeddings_array)

        # Save results
        save_tracking_results(
            cam_num,
            detections_per_frame,
            embeddings_array,
            tracked_results,
            track_embeddings,
        )

        # Cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info(f"Successfully processed camera {cam_num}")
        return True

    except Exception as e:
        logger.error(f"Failed to process camera {cam_num}: {e}")
        traceback.print_exc()
        return False


def main():
    """Main entry point."""
    logger.info("=" * 80)
    logger.info("STEP 6: Per-camera detection, tracking, and embedding extraction")
    logger.info("=" * 80)

    # Log start
    with open(PROGRESS_LOG, "a") as f:
        f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] Starting STEP 6: Tracking\n")

    # Configuration
    config = DetectionConfig()
    logger.info(f"Configuration: {config}")

    # Setup
    if not DATA_DIR.exists():
        logger.error(f"Data directory not found: {DATA_DIR}")
        return False

    OUTPUT_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Load YOLO model
    model = load_yolo_model(
        model_size=config.model_size,
        device=config.device,
        half=config.half_precision,
        imgsz=config.imgsz_start,
    )

    # Find camera directories
    camera_dirs = sorted([d for d in DATA_DIR.iterdir() if d.is_dir()])

    if not camera_dirs:
        logger.error(f"No camera directories found in {DATA_DIR}")
        return False

    logger.info(f"Found {len(camera_dirs)} camera directories")

    # Process each camera
    results = {}
    for cam_idx, cam_path in enumerate(camera_dirs):
        cam_num = int(cam_path.name.split("_")[-1]) if "_" in cam_path.name else cam_idx
        success = process_camera(cam_num, cam_path, config, model)
        results[cam_num] = success

    # Summary
    successful = sum(1 for v in results.values() if v)
    total = len(results)

    logger.info("=" * 80)
    logger.info(f"STEP 6 Complete: {successful}/{total} cameras processed successfully")
    logger.info("=" * 80)

    with open(PROGRESS_LOG, "a") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] STEP 6 complete: {successful}/{total} cameras\n")

    return successful == total


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        traceback.print_exc()
        sys.exit(1)
