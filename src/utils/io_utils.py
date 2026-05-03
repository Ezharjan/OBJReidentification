"""
I/O Utilities for Cross-Camera Re-Identification Pipeline.

Provides functions for loading/saving MOT-format tracks, metadata, embeddings,
and other I/O operations needed across the pipeline.
"""

import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime


# Setup PROJECT_ROOT for imports from any file in the pipeline
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


# ==============================================================================
# MOT FORMAT I/O
# ==============================================================================


def load_mot_tracks(path: Path) -> List[Tuple]:
    """
    Load MOT-format tracking file.

    MOT format: frame,id,x,y,w,h,conf,cls,vis (comma-separated, 1-indexed frame)

    Args:
        path: Path to MOT format .txt file

    Returns:
        List of (frame, id, x, y, w, h, conf, cls, vis) tuples with 0-indexed frame
        Returns empty list if file doesn't exist.

    Raises:
        ValueError: If file is malformed
    """
    path = Path(path)
    tracks = []

    if not path.exists():
        logging.warning(f"MOT file not found: {path}")
        return tracks

    try:
        with open(path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line or line.startswith('#'):
                    continue

                try:
                    parts = line.split(',')
                    if len(parts) < 9:
                        logging.warning(
                            f"Line {line_num} in {path} has < 9 fields, skipping"
                        )
                        continue

                    frame = int(parts[0]) - 1  # Convert to 0-indexed
                    track_id = int(parts[1])
                    x, y, w, h = float(parts[2]), float(parts[3]), float(
                        parts[4]
                    ), float(parts[5])
                    conf = float(parts[6])
                    cls = int(parts[7])
                    vis = float(parts[8])

                    tracks.append((frame, track_id, x, y, w, h, conf, cls, vis))

                except (ValueError, IndexError) as e:
                    logging.warning(
                        f"Error parsing line {line_num} in {path}: {e}"
                    )
                    continue

    except Exception as e:
        logging.error(f"Error reading MOT file {path}: {e}")
        raise ValueError(f"Malformed MOT file: {path}") from e

    logging.info(f"Loaded {len(tracks)} tracks from {path}")
    return tracks


def save_mot_tracks(tracks: List[Tuple], path: Path) -> None:
    """
    Save tracks in MOT format.

    MOT format: frame,id,x,y,w,h,conf,cls,vis (comma-separated, 1-indexed frame)

    Args:
        tracks: List of (frame, id, x, y, w, h, conf, cls, vis) tuples (0-indexed frame)
        path: Output path

    Returns:
        None
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(path, 'w') as f:
            for frame, track_id, x, y, w, h, conf, cls, vis in sorted(tracks):
                # Convert to 1-indexed frame
                line = f"{int(frame)+1},{int(track_id)},{x:.2f},{y:.2f},{w:.2f},"
                line += f"{h:.2f},{conf:.2f},{int(cls)},{vis:.2f}\n"
                f.write(line)

        logging.info(f"Saved {len(tracks)} tracks to {path}")

    except Exception as e:
        logging.error(f"Error writing MOT file {path}: {e}")
        raise


# ==============================================================================
# METADATA & CONFIGURATION I/O
# ==============================================================================


def load_meta(project_root: Optional[Path] = None) -> Dict[str, Any]:
    """
    Load metadata from data/processed/meta.json.

    Args:
        project_root: Project root directory. If None, uses PROJECT_ROOT.

    Returns:
        Metadata dict. Returns {} if file doesn't exist.
    """
    if project_root is None:
        project_root = PROJECT_ROOT

    meta_path = project_root / "data" / "processed" / "meta.json"

    if not meta_path.exists():
        logging.warning(f"Meta file not found: {meta_path}")
        return {}

    try:
        with open(meta_path, 'r') as f:
            meta = json.load(f)
        logging.info(f"Loaded metadata from {meta_path}")
        return meta
    except Exception as e:
        logging.error(f"Error reading meta.json: {e}")
        return {}


def save_meta(meta: Dict[str, Any], project_root: Optional[Path] = None) -> None:
    """
    Save metadata to data/processed/meta.json.

    Args:
        meta: Metadata dict
        project_root: Project root directory. If None, uses PROJECT_ROOT.

    Returns:
        None
    """
    if project_root is None:
        project_root = PROJECT_ROOT

    meta_path = project_root / "data" / "processed" / "meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        logging.info(f"Saved metadata to {meta_path}")
    except Exception as e:
        logging.error(f"Error writing meta.json: {e}")
        raise


def load_dataset_name(project_root: Optional[Path] = None) -> str:
    """
    Load dataset name from data/DATASET_USED.txt.

    Args:
        project_root: Project root directory. If None, uses PROJECT_ROOT.

    Returns:
        Dataset name (string). Returns empty string if file doesn't exist.
    """
    if project_root is None:
        project_root = PROJECT_ROOT

    dataset_path = project_root / "data" / "DATASET_USED.txt"

    if not dataset_path.exists():
        logging.warning(f"Dataset name file not found: {dataset_path}")
        return ""

    try:
        with open(dataset_path, 'r') as f:
            dataset = f.read().strip()
        logging.info(f"Loaded dataset name: {dataset}")
        return dataset
    except Exception as e:
        logging.error(f"Error reading DATASET_USED.txt: {e}")
        return ""


# ==============================================================================
# GLOBAL IDs & EMBEDDINGS I/O
# ==============================================================================


def load_global_ids(project_root: Optional[Path] = None) -> Dict[str, Any]:
    """
    Load global ID mapping from outputs/cache/global_ids.json.

    Format:
        {
            "global_to_cameras": {global_id: [cam_id, cam_id, ...]},
            "camera_to_global": {cam_id: {local_id: global_id}}
        }

    Args:
        project_root: Project root directory. If None, uses PROJECT_ROOT.

    Returns:
        Global IDs dict. Returns empty dict if file doesn't exist.
    """
    if project_root is None:
        project_root = PROJECT_ROOT

    ids_path = project_root / "outputs" / "cache" / "global_ids.json"

    if not ids_path.exists():
        logging.warning(f"Global IDs file not found: {ids_path}")
        return {}

    try:
        with open(ids_path, 'r') as f:
            global_ids = json.load(f)
        logging.info(f"Loaded global IDs from {ids_path}")
        return global_ids
    except Exception as e:
        logging.error(f"Error reading global_ids.json: {e}")
        return {}


def save_global_ids(
    global_ids: Dict[str, Any],
    project_root: Optional[Path] = None
) -> None:
    """
    Save global ID mapping to outputs/cache/global_ids.json.

    Args:
        global_ids: Global IDs dict
        project_root: Project root directory. If None, uses PROJECT_ROOT.

    Returns:
        None
    """
    if project_root is None:
        project_root = PROJECT_ROOT

    ids_path = project_root / "outputs" / "cache" / "global_ids.json"
    ids_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(ids_path, 'w') as f:
            json.dump(global_ids, f, indent=2)
        logging.info(f"Saved global IDs to {ids_path}")
    except Exception as e:
        logging.error(f"Error writing global_ids.json: {e}")
        raise


def load_track_embeddings(cam_dir: Path) -> Dict[int, List]:
    """
    Load track embeddings from track_embeddings.pkl.

    Format: {track_id: [embedding1, embedding2, ...]}

    Args:
        cam_dir: Camera directory (e.g., data/processed/camera_01)

    Returns:
        Dict mapping track_id to list of embeddings (np.ndarray).
        Returns empty dict if file doesn't exist.
    """
    cam_dir = Path(cam_dir)
    emb_path = cam_dir / "track_embeddings.pkl"

    if not emb_path.exists():
        logging.warning(f"Embeddings file not found: {emb_path}")
        return {}

    try:
        with open(emb_path, 'rb') as f:
            embeddings = pickle.load(f)
        logging.info(f"Loaded {len(embeddings)} track embeddings from {emb_path}")
        return embeddings
    except Exception as e:
        logging.error(f"Error reading track_embeddings.pkl: {e}")
        return {}


def save_track_embeddings(embeddings: Dict[int, List], cam_dir: Path) -> None:
    """
    Save track embeddings to track_embeddings.pkl.

    Args:
        embeddings: Dict mapping track_id to list of embeddings
        cam_dir: Camera directory (e.g., data/processed/camera_01)

    Returns:
        None
    """
    cam_dir = Path(cam_dir)
    emb_path = cam_dir / "track_embeddings.pkl"
    emb_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(emb_path, 'wb') as f:
            pickle.dump(embeddings, f)
        logging.info(f"Saved {len(embeddings)} track embeddings to {emb_path}")
    except Exception as e:
        logging.error(f"Error writing track_embeddings.pkl: {e}")
        raise


# ==============================================================================
# DIRECTORY UTILITIES
# ==============================================================================


def ensure_dir(path: Path) -> Path:
    """
    Create directory if it doesn't exist (mkdir -p equivalent).

    Args:
        path: Directory path

    Returns:
        The path object (newly created or existing)
    """
    path = Path(path)
    try:
        path.mkdir(parents=True, exist_ok=True)
        return path
    except Exception as e:
        logging.error(f"Error creating directory {path}: {e}")
        raise


def get_camera_dirs(
    project_root: Optional[Path] = None,
    sort: bool = True
) -> List[Path]:
    """
    Get sorted list of camera directories from data/processed/.

    Args:
        project_root: Project root directory. If None, uses PROJECT_ROOT.
        sort: Whether to sort by camera name

    Returns:
        List of Path objects to camera_* directories, sorted if requested.
        Returns empty list if processed dir doesn't exist.
    """
    if project_root is None:
        project_root = PROJECT_ROOT

    processed_dir = project_root / "data" / "processed"

    if not processed_dir.exists():
        logging.warning(f"Processed directory not found: {processed_dir}")
        return []

    try:
        cam_dirs = [
            d for d in processed_dir.iterdir()
            if d.is_dir() and d.name.startswith("camera_")
        ]

        if sort:
            cam_dirs.sort()

        logging.info(f"Found {len(cam_dirs)} camera directories")
        return cam_dirs

    except Exception as e:
        logging.error(f"Error listing camera directories: {e}")
        return []


def get_cache_dir(
    project_root: Optional[Path] = None,
    cam_id: Optional[int] = None
) -> Path:
    """
    Get cache directory for a camera.

    Args:
        project_root: Project root directory. If None, uses PROJECT_ROOT.
        cam_id: Camera ID (1-indexed). If None, returns base cache dir.

    Returns:
        Path to cache directory. Creates it if it doesn't exist.
    """
    if project_root is None:
        project_root = PROJECT_ROOT

    if cam_id is None:
        cache_dir = project_root / "outputs" / "cache"
    else:
        cache_dir = project_root / "outputs" / "cache" / f"cam_{cam_id}"

    ensure_dir(cache_dir)
    return cache_dir


# ==============================================================================
# LOGGING UTILITIES
# ==============================================================================


def log_progress(project_root: Optional[Path], message: str) -> None:
    """
    Append timestamped message to PROGRESS.log.

    Args:
        project_root: Project root directory. If None, uses PROJECT_ROOT.
        message: Message to log

    Returns:
        None
    """
    if project_root is None:
        project_root = PROJECT_ROOT

    progress_path = project_root / "PROGRESS.log"

    try:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(progress_path, 'a') as f:
            f.write(f"[{timestamp}] {message}\n")

        logging.info(f"[PROGRESS] {message}")

    except Exception as e:
        logging.error(f"Error writing to PROGRESS.log: {e}")


def setup_logger(
    name: str,
    log_file: Path,
    level: int = logging.DEBUG
) -> logging.Logger:
    """
    Create and configure a logger with file and console handlers.

    Args:
        name: Logger name
        log_file: Path to log file
        level: Logging level

    Returns:
        Configured logger instance
    """
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()

    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(level)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)

    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    # Add handlers
    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger
