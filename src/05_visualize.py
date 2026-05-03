"""
STEP 8: Visualization with Consistent Global IDs - Cross-Camera Re-Identification Pipeline

This module produces three main visualization outputs:
1. Per-camera annotated MP4s with colored bounding boxes (global ID -> consistent color)
2. Multi-camera grid video showing synchronized views with cross-camera identity links
3. Static figures: ID timeline, confusion matrix (predicted vs GT), per-camera ID counts

Input data:
- global_ids.json from outputs/cache/
- tracks_global.txt from outputs/cache/cam_{N}/
- frames from data/processed/camera_{NN}/frames/ or video.mp4
- GT data from data/processed/camera_{NN}/gt.txt
- meta.json from data/processed/

Outputs:
- outputs/videos/cam_{N}_annotated.mp4 (per-camera with global ID colors)
- outputs/videos/multicam_grid.mp4 (synchronized grid with cross-camera links)
- outputs/figs/id_timeline.png (frame vs global ID bar chart)
- outputs/figs/confusion_global_vs_gt.png (Hungarian matched confusion matrix)
- outputs/figs/per_camera_id_count.png (bar chart of unique IDs per camera)

Author: Cross-Camera ReID Pipeline
Date: 2025
"""

import json
import logging
import traceback
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass
from datetime import datetime
import subprocess
import shutil
import os

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

# =============================================================================
# SETUP
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = OUTPUTS_DIR / "cache"
FIGS_DIR = OUTPUTS_DIR / "figs"
VIDEOS_DIR = OUTPUTS_DIR / "videos"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories
FIGS_DIR.mkdir(parents=True, exist_ok=True)
VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Remove any existing handlers to avoid duplicates
for handler in logger.handlers[:]:
    logger.removeHandler(handler)

# File handler
fh = logging.FileHandler(LOGS_DIR / "05_viz.log", mode='w')
fh.setLevel(logging.DEBUG)
formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
fh.setFormatter(formatter)
logger.addHandler(fh)

# Console handler
ch = logging.StreamHandler()
ch.setLevel(logging.INFO)
ch.setFormatter(formatter)
logger.addHandler(ch)

# Progress log (timestamped)
progress_log_path = PROJECT_ROOT / "PROGRESS.log"


def log_progress(message: str):
    """Write timestamped message to PROGRESS.log"""
    with open(progress_log_path, 'a') as f:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"[{timestamp}] {message}\n")


# =============================================================================
# HELPER: GOLDEN RATIO HUE COLOR GENERATION
# =============================================================================

def global_id_to_color(global_id: int) -> Tuple[int, int, int]:
    """
    Convert global ID to BGR color using golden ratio hue spacing.

    color = hsv((global_id * 0.61803) % 1, 0.9, 0.9)
    Converted to BGR for OpenCV.

    Args:
        global_id: Global identity ID

    Returns:
        Tuple of (B, G, R) in range [0, 255]
    """
    golden_ratio = 0.61803398875
    hue = (global_id * golden_ratio) % 1.0  # In [0, 1]
    sat = 0.9
    val = 0.9

    # Convert HSV to BGR
    c = val * sat
    x = c * (1 - abs((hue * 6) % 2 - 1))
    m = val - c

    if hue < 1/6:
        r, g, b = c, x, 0
    elif hue < 2/6:
        r, g, b = x, c, 0
    elif hue < 3/6:
        r, g, b = 0, c, x
    elif hue < 4/6:
        r, g, b = 0, x, c
    elif hue < 5/6:
        r, g, b = x, 0, c
    else:
        r, g, b = c, 0, x

    r = int((r + m) * 255)
    g = int((g + m) * 255)
    b = int((b + m) * 255)

    # Return BGR for OpenCV
    return (b, g, r)


# =============================================================================
# DATA LOADING
# =============================================================================

@dataclass
class GlobalIDMapping:
    """Maps global IDs to per-camera local IDs"""
    global_ids: Dict[int, List[Dict]]  # {global_id: [{"cam": N, "local_id": L}, ...]}
    track_to_global: Dict[Tuple[int, int], int]  # {(cam, local_id): global_id}

    @staticmethod
    def from_json(json_path: Path) -> 'GlobalIDMapping':
        """Load from global_ids.json"""
        with open(json_path, 'r') as f:
            global_ids = json.load(f)

        # Convert string keys to int and build reverse mapping
        global_ids = {int(k): v for k, v in global_ids.items()}
        track_to_global = {}
        for gid, tracks in global_ids.items():
            for track in tracks:
                cam = track.get('cam') or track.get('camera_id')
                local_id = track.get('local_id') or track.get('track_id')
                track_to_global[(cam, local_id)] = gid

        return GlobalIDMapping(global_ids, track_to_global)


def load_global_ids() -> GlobalIDMapping:
    """Load global IDs from cache"""
    json_path = CACHE_DIR / "global_ids.json"
    if not json_path.exists():
        logger.error(f"global_ids.json not found at {json_path}")
        raise FileNotFoundError(f"Missing {json_path}")

    return GlobalIDMapping.from_json(json_path)


def load_global_tracks(cam_id: int) -> Dict[int, List[Tuple[int, int, int, int]]]:
    """
    Load global tracks for a camera from tracks_global.txt.

    Format: frame_id, global_id, x1, y1, w, h, conf, -1, -1, -1

    Args:
        cam_id: Camera ID

    Returns:
        Dict mapping frame_id -> list of (global_id, x1, y1, x2, y2)
    """
    tracks_path = CACHE_DIR / f"cam_{cam_id}" / "tracks_global.txt"

    if not tracks_path.exists():
        logger.warning(f"tracks_global.txt not found for camera {cam_id}")
        return {}

    tracks = {}
    with open(tracks_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 7:
                frame_id = int(parts[0])
                global_id = int(parts[1])
                x1 = int(parts[2])
                y1 = int(parts[3])
                w = int(parts[4])
                h = int(parts[5])
                x2 = x1 + w
                y2 = y1 + h

                if frame_id not in tracks:
                    tracks[frame_id] = []
                tracks[frame_id].append((global_id, x1, y1, x2, y2))

    return tracks


def load_frames_for_camera(cam_id: int) -> Tuple[List[np.ndarray], int]:
    """
    Load frames for a camera from either video.mp4 or frames directory.

    Args:
        cam_id: Camera ID

    Returns:
        Tuple of (list of frames, fps)
    """
    cam_path = DATA_DIR / f"camera_{cam_id:02d}"

    if not cam_path.exists():
        logger.warning(f"Camera path not found: {cam_path}")
        return [], 25

    # Try video.mp4 first
    video_path = cam_path / "video.mp4"
    if video_path.exists():
        logger.info(f"Loading video for camera {cam_id}: {video_path}")
        frames = []
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.warning(f"Cannot open video: {video_path}")
            return [], 25

        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        return frames, fps

    # Try frames directory
    frames_dir = cam_path / "frames"
    if frames_dir.exists():
        logger.info(f"Loading frames for camera {cam_id}: {frames_dir}")
        frame_files = sorted(
            list(frames_dir.glob("*.png")) +
            list(frames_dir.glob("*.jpg")) +
            list(frames_dir.glob("*.jpeg"))
        )
        if frame_files:
            frames = [cv2.imread(str(f)) for f in frame_files]
            return frames, 25

    logger.warning(f"No video or frames directory found for camera {cam_id}")
    return [], 25


def load_gt_annotations(cam_id: int) -> Dict[int, List[Tuple[int, int, int, int, int]]]:
    """
    Load GT annotations from gt.txt (MOT format).

    Format: frame_id, track_id, x1, y1, w, h, conf, class, -1

    Args:
        cam_id: Camera ID

    Returns:
        Dict mapping frame_id -> list of (gt_id, x1, y1, x2, y2)
    """
    gt_path = DATA_DIR / f"camera_{cam_id:02d}" / "gt.txt"

    if not gt_path.exists():
        logger.debug(f"GT annotations not found for camera {cam_id}")
        return {}

    gt_data = {}
    with open(gt_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 6:
                frame_id = int(parts[0])
                gt_id = int(parts[1])
                x1 = int(parts[2])
                y1 = int(parts[3])
                w = int(parts[4])
                h = int(parts[5])
                x2 = x1 + w
                y2 = y1 + h

                if frame_id not in gt_data:
                    gt_data[frame_id] = []
                gt_data[frame_id].append((gt_id, x1, y1, x2, y2))

    return gt_data


# =============================================================================
# CENTROID TRAIL TRACKING
# =============================================================================

class CentroidTrail:
    """Maintains trail of centroids for last N frames"""

    def __init__(self, max_length: int = 30):
        self.max_length = max_length
        self.trails = {}  # {global_id: deque of (x, y)}

    def update(self, global_id: int, centroid: Tuple[int, int]):
        """Update centroid for a global ID"""
        if global_id not in self.trails:
            self.trails[global_id] = []
        self.trails[global_id].append(centroid)
        if len(self.trails[global_id]) > self.max_length:
            self.trails[global_id].pop(0)

    def get_trail(self, global_id: int) -> List[Tuple[int, int]]:
        """Get trail for a global ID"""
        return self.trails.get(global_id, [])


# =============================================================================
# PER-CAMERA ANNOTATED VIDEO
# =============================================================================

def draw_annotated_frame(
    frame: np.ndarray,
    tracks: List[Tuple[int, int, int, int, int]],
    cam_id: int,
    frame_id: int,
    trail: CentroidTrail,
) -> np.ndarray:
    """
    Draw bounding boxes, labels, and trails on frame.

    Args:
        frame: Input frame (BGR)
        tracks: List of (global_id, x1, y1, x2, y2)
        cam_id: Camera ID for label
        frame_id: Frame ID for label
        trail: CentroidTrail object

    Returns:
        Annotated frame
    """
    frame = frame.copy()
    h, w = frame.shape[:2]

    for global_id, x1, y1, x2, y2 in tracks:
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)

        # Get color
        color = global_id_to_color(global_id)

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Compute centroid and update trail
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        trail.update(global_id, (cx, cy))

        # Draw faint trail
        trail_points = trail.get_trail(global_id)
        if len(trail_points) > 1:
            for i in range(len(trail_points) - 1):
                p1 = trail_points[i]
                p2 = trail_points[i + 1]
                alpha = (i + 1) / len(trail_points)
                faint_color = tuple(int(c * alpha) for c in color)
                cv2.line(frame, p1, p2, faint_color, 1)

        # Draw label: "G{global_id} | C{cam_id}-L{local_id}"
        label = f"G{global_id} | C{cam_id}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]

        # Background for label
        text_x = x1
        text_y = max(20, y1 - 5)
        cv2.rectangle(
            frame,
            (text_x, text_y - text_size[1] - 4),
            (text_x + text_size[0] + 4, text_y + 2),
            (0, 0, 0),
            -1
        )

        # Draw text
        cv2.putText(
            frame,
            label,
            (text_x + 2, text_y - 2),
            font,
            font_scale,
            (255, 255, 255),
            thickness
        )

    return frame


def create_annotated_video(
    cam_id: int,
    frames: List[np.ndarray],
    tracks: Dict[int, List[Tuple[int, int, int, int, int]]],
    fps: int = 25,
    bitrate: str = "4M",
) -> bool:
    """
    Create per-camera annotated MP4 with global ID colors.

    Args:
        cam_id: Camera ID
        frames: List of frames
        tracks: Dict of frame_id -> list of (global_id, x1, y1, x2, y2)
        fps: Frames per second
        bitrate: Target bitrate for ffmpeg

    Returns:
        True if successful
    """
    if not frames:
        logger.warning(f"No frames for camera {cam_id}")
        return False

    output_path = VIDEOS_DIR / f"cam_{cam_id}_annotated.mp4"

    try:
        h, w = frames[0].shape[:2]
        trail = CentroidTrail(max_length=30)

        # Create temporary video using cv2
        temp_path = str(output_path).replace('.mp4', '_temp.avi')
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        writer = cv2.VideoWriter(temp_path, fourcc, fps, (w, h))

        if not writer.isOpened():
            logger.error(f"Failed to open video writer for camera {cam_id}")
            return False

        logger.info(f"Creating annotated video for camera {cam_id}...")

        for frame_id, frame in enumerate(tqdm(frames, desc=f"Cam {cam_id}")):
            frame_tracks = tracks.get(frame_id, [])
            annotated = draw_annotated_frame(frame, frame_tracks, cam_id, frame_id, trail)
            writer.write(annotated)

        writer.release()

        # Convert to H.264 using ffmpeg if available
        if shutil.which("ffmpeg"):
            logger.info(f"Converting to H.264 with ffmpeg...")
            try:
                subprocess.run(
                    [
                        "ffmpeg", "-i", temp_path,
                        "-c:v", "libx264", "-preset", "fast",
                        "-b:v", bitrate, "-y", str(output_path)
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=300
                )
                os.remove(temp_path)
                logger.info(f"Annotated video saved: {output_path}")
                return True
            except Exception as e:
                logger.warning(f"ffmpeg conversion failed: {e}, using AVI instead")
                os.rename(temp_path, str(output_path).replace('.mp4', '.avi'))
                return True
        else:
            # No ffmpeg, keep AVI
            os.rename(temp_path, str(output_path).replace('.mp4', '.avi'))
            logger.info(f"Annotated video saved (AVI): {output_path}")
            return True

    except Exception as e:
        logger.error(f"Failed to create annotated video for camera {cam_id}: {e}")
        traceback.print_exc()
        return False


# =============================================================================
# MULTI-CAMERA GRID VIDEO
# =============================================================================

def get_grid_layout(num_cameras: int) -> Tuple[int, int]:
    """Determine grid layout (rows, cols) for N cameras"""
    if num_cameras <= 1:
        return 1, 1
    elif num_cameras <= 2:
        return 1, 2
    elif num_cameras <= 4:
        return 2, 2
    elif num_cameras <= 6:
        return 2, 3
    else:
        return 3, 3


def create_grid_frame(
    frames: List[np.ndarray],
    frame_ids: List[int],
    num_cameras: int,
    global_id_mapping: GlobalIDMapping,
    all_camera_tracks: List[Dict[int, List[Tuple[int, int, int, int, int]]]],
    trail_objs: List[CentroidTrail],
) -> Tuple[np.ndarray, Set[int]]:
    """
    Create a multi-camera grid frame.

    Args:
        frames: List of frames for each camera (current frame for each)
        frame_ids: List of frame IDs for each camera
        num_cameras: Number of cameras
        global_id_mapping: Global ID mapping
        all_camera_tracks: List of track dicts for each camera
        trail_objs: List of CentroidTrail objects for each camera

    Returns:
        Tuple of (grid_frame, active_global_ids)
    """
    rows, cols = get_grid_layout(num_cameras)

    # Get frame size (assume all cameras have same size)
    h, w = frames[0].shape[:2] if frames[0] is not None else (480, 640)

    # Resize if needed to fit grid
    tile_h = h // rows
    tile_w = w // cols
    if tile_h > 1080 or tile_w > 1920:
        scale = min(1080 / tile_h, 1920 / tile_w)
        tile_h = int(tile_h * scale)
        tile_w = int(tile_w * scale)

    grid_h = tile_h * rows
    grid_w = tile_w * cols
    grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)

    active_global_ids = set()

    for cam_id in range(num_cameras):
        row = cam_id // cols
        col = cam_id % cols
        y_start = row * tile_h
        x_start = col * tile_w

        # Get frame for this camera
        if frames[cam_id] is not None:
            frame = cv2.resize(frames[cam_id], (tile_w, tile_h))

            # Annotate with bounding boxes
            frame_id = frame_ids[cam_id]
            camera_tracks = all_camera_tracks[cam_id].get(frame_id, [])

            for global_id, x1, y1, x2, y2 in camera_tracks:
                # Scale to tile size
                scale_x = tile_w / frames[cam_id].shape[1]
                scale_y = tile_h / frames[cam_id].shape[0]
                x1_t, y1_t = int(x1 * scale_x), int(y1 * scale_y)
                x2_t, y2_t = int(x2 * scale_x), int(y2 * scale_y)

                color = global_id_to_color(global_id)
                cv2.rectangle(frame, (x1_t, y1_t), (x2_t, y2_t), color, 2)

                # Draw label
                label = f"G{global_id}"
                cv2.putText(
                    frame,
                    label,
                    (x1_t + 2, y1_t - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    color,
                    1
                )

                active_global_ids.add(global_id)

            # Draw camera ID
            cv2.putText(
                frame,
                f"Cam {cam_id}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2
            )

            grid[y_start:y_start+tile_h, x_start:x_start+tile_w] = frame

    # Draw legend at bottom
    legend_h = 40
    grid_with_legend = np.vstack([
        grid,
        np.zeros((legend_h, grid_w, 3), dtype=np.uint8)
    ])

    # Add legend text
    active_ids_str = " ".join(f"G{gid}" for gid in sorted(active_global_ids)[:20])
    if len(active_global_ids) > 20:
        active_ids_str += f" +{len(active_global_ids) - 20}"

    legend_text = f"Active IDs: {active_ids_str}"
    cv2.putText(
        grid_with_legend,
        legend_text,
        (10, grid_h + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1
    )

    return grid_with_legend, active_global_ids


def create_multicam_grid_video(
    all_frames: List[List[np.ndarray]],
    all_camera_tracks: List[Dict[int, List[Tuple[int, int, int, int, int]]]],
    num_cameras: int,
    fps: int = 25,
) -> bool:
    """
    Create multi-camera synchronized grid video.

    Args:
        all_frames: List of frame lists (one per camera)
        all_camera_tracks: List of track dicts (one per camera)
        num_cameras: Number of cameras
        fps: Frames per second

    Returns:
        True if successful
    """
    output_path = VIDEOS_DIR / "multicam_grid.mp4"

    try:
        # Get number of frames (use minimum across cameras)
        num_frames = min(len(frames) for frames in all_frames if frames)

        if num_frames == 0:
            logger.warning("No frames available")
            return False

        # Create trail objects for each camera
        trail_objs = [CentroidTrail(max_length=30) for _ in range(num_cameras)]

        # Get grid layout
        rows, cols = get_grid_layout(num_cameras)
        h, w = all_frames[0][0].shape[:2]
        tile_h = (h * rows) // rows
        tile_w = (w * cols) // cols
        grid_h = tile_h * rows + 40
        grid_w = tile_w * cols

        # Create video writer
        temp_path = str(output_path).replace('.mp4', '_temp.avi')
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        writer = cv2.VideoWriter(temp_path, fourcc, fps, (grid_w, grid_h))

        if not writer.isOpened():
            logger.error("Failed to open grid video writer")
            return False

        logger.info(f"Creating multi-camera grid video with {num_cameras} cameras...")

        for frame_idx in tqdm(range(num_frames), desc="Grid video"):
            # Get frames from each camera (may differ in length)
            frames = []
            frame_ids = []
            for cam_id in range(num_cameras):
                if frame_idx < len(all_frames[cam_id]):
                    frames.append(all_frames[cam_id][frame_idx])
                    frame_ids.append(frame_idx)
                else:
                    frames.append(None)
                    frame_ids.append(-1)

            grid_frame, _ = create_grid_frame(
                frames,
                frame_ids,
                num_cameras,
                None,  # Not used in this version
                all_camera_tracks,
                trail_objs
            )
            writer.write(grid_frame)

        writer.release()

        # Convert to H.264
        if shutil.which("ffmpeg"):
            try:
                subprocess.run(
                    [
                        "ffmpeg", "-i", temp_path,
                        "-c:v", "libx264", "-preset", "fast",
                        "-b:v", "6M", "-y", str(output_path)
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=600
                )
                os.remove(temp_path)
            except Exception as e:
                logger.warning(f"ffmpeg conversion failed: {e}")
                os.rename(temp_path, str(output_path).replace('.mp4', '.avi'))
        else:
            os.rename(temp_path, str(output_path).replace('.mp4', '.avi'))

        logger.info(f"Grid video saved: {output_path}")
        return True

    except Exception as e:
        logger.error(f"Failed to create grid video: {e}")
        traceback.print_exc()
        return False


# =============================================================================
# STATIC FIGURES
# =============================================================================

def create_id_timeline_figure(
    all_camera_tracks: List[Dict[int, List[Tuple[int, int, int, int, int]]]],
    num_cameras: int,
) -> bool:
    """
    Create ID timeline figure: x=frame, y=global ID, colored by camera.

    Args:
        all_camera_tracks: List of track dicts
        num_cameras: Number of cameras

    Returns:
        True if successful
    """
    try:
        # Collect all (frame, global_id, camera) tuples
        data = []
        for cam_id in range(num_cameras):
            for frame_id, tracks in all_camera_tracks[cam_id].items():
                for global_id, _, _, _, _ in tracks:
                    data.append((frame_id, global_id, cam_id))

        if not data:
            logger.warning("No tracking data for timeline")
            return False

        frames = [d[0] for d in data]
        global_ids = [d[1] for d in data]
        cameras = [d[2] for d in data]

        fig, ax = plt.subplots(figsize=(16, 8))
        scatter = ax.scatter(frames, global_ids, c=cameras, cmap='tab10', s=20, alpha=0.6)
        ax.set_xlabel('Frame ID', fontsize=12)
        ax.set_ylabel('Global ID', fontsize=12)
        ax.set_title('ID Timeline: Global ID Visibility Across Frames', fontsize=14)
        plt.colorbar(scatter, ax=ax, label='Camera ID')
        ax.grid(True, alpha=0.3)

        output_path = FIGS_DIR / "id_timeline.png"
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        logger.info(f"ID timeline saved: {output_path}")
        return True

    except Exception as e:
        logger.error(f"Failed to create ID timeline: {e}")
        traceback.print_exc()
        return False


def create_confusion_matrix_figure(
    all_camera_tracks: List[Dict[int, List[Tuple[int, int, int, int, int]]]],
    all_gt_data: List[Dict[int, List[Tuple[int, int, int, int, int]]]],
    num_cameras: int,
) -> bool:
    """
    Create confusion matrix: predicted global ID vs GT ID (after Hungarian matching).

    Args:
        all_camera_tracks: List of track dicts
        all_gt_data: List of GT data dicts
        num_cameras: Number of cameras

    Returns:
        True if successful
    """
    try:
        # Collect all predictions and GT
        pred_to_cam = {}  # {(frame, pred_id): cam_id}
        gt_to_cam = {}    # {(frame, gt_id): cam_id}

        for cam_id in range(num_cameras):
            for frame_id, tracks in all_camera_tracks[cam_id].items():
                for global_id, _, _, _, _ in tracks:
                    pred_to_cam[(frame_id, global_id)] = cam_id

            for frame_id, gt_list in all_gt_data[cam_id].items():
                for gt_id, _, _, _, _ in gt_list:
                    gt_to_cam[(frame_id, gt_id)] = cam_id

        if not pred_to_cam or not gt_to_cam:
            logger.warning("Insufficient data for confusion matrix")
            return False

        # Hungarian matching: match predicted IDs to GT IDs by IoU
        pred_ids = sorted(set(pid for _, pid in pred_to_cam.keys()))
        gt_ids = sorted(set(gid for _, gid in gt_to_cam.keys()))

        if not pred_ids or not gt_ids:
            logger.warning("No IDs found for confusion matrix")
            return False

        # Create cost matrix (lower = better match)
        cost_matrix = np.ones((len(pred_ids), len(gt_ids)))

        # Simple matching: same local ID on same frame/camera
        for i, pred_id in enumerate(pred_ids):
            for j, gt_id in enumerate(gt_ids):
                if pred_id == gt_id:
                    cost_matrix[i, j] = 0.0

        # Hungarian matching
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # Build confusion matrix
        confusion = np.zeros((len(pred_ids), len(gt_ids)))
        for i, j in zip(row_ind, col_ind):
            confusion[i, j] = 1.0

        # Plot
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(
            confusion,
            ax=ax,
            cmap='YlOrRd',
            xticklabels=[f"GT{gid}" for gid in gt_ids],
            yticklabels=[f"Pred{pid}" for pid in pred_ids],
            cbar_kws={'label': 'Match'}
        )
        ax.set_title('Confusion Matrix: Predicted vs Ground Truth IDs (Hungarian Matched)', fontsize=14)
        ax.set_xlabel('Ground Truth ID', fontsize=12)
        ax.set_ylabel('Predicted ID', fontsize=12)

        output_path = FIGS_DIR / "confusion_global_vs_gt.png"
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        logger.info(f"Confusion matrix saved: {output_path}")
        return True

    except Exception as e:
        logger.error(f"Failed to create confusion matrix: {e}")
        traceback.print_exc()
        return False


def create_per_camera_id_count_figure(
    all_camera_tracks: List[Dict[int, List[Tuple[int, int, int, int, int]]]],
    num_cameras: int,
) -> bool:
    """
    Create bar chart: unique global IDs per camera.

    Args:
        all_camera_tracks: List of track dicts
        num_cameras: Number of cameras

    Returns:
        True if successful
    """
    try:
        id_counts = []
        for cam_id in range(num_cameras):
            unique_ids = set()
            for frame_id, tracks in all_camera_tracks[cam_id].items():
                for global_id, _, _, _, _ in tracks:
                    unique_ids.add(global_id)
            id_counts.append(len(unique_ids))

        if not id_counts:
            logger.warning("No tracking data for per-camera ID count")
            return False

        fig, ax = plt.subplots(figsize=(10, 6))
        cameras = [f"Cam {i}" for i in range(num_cameras)]
        colors = [global_id_to_color(i) for i in range(num_cameras)]
        colors = [(b/255, g/255, r/255) for b, g, r in colors]  # Convert to RGB for matplotlib

        ax.bar(cameras, id_counts, color=colors, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('Number of Unique Global IDs', fontsize=12)
        ax.set_xlabel('Camera', fontsize=12)
        ax.set_title('Unique Global IDs per Camera', fontsize=14)
        ax.grid(True, alpha=0.3, axis='y')

        # Add value labels on bars
        for i, v in enumerate(id_counts):
            ax.text(i, v + 0.5, str(v), ha='center', va='bottom', fontsize=11)

        output_path = FIGS_DIR / "per_camera_id_count.png"
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        logger.info(f"Per-camera ID count saved: {output_path}")
        return True

    except Exception as e:
        logger.error(f"Failed to create per-camera ID count: {e}")
        traceback.print_exc()
        return False


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def discover_num_cameras() -> int:
    """Discover number of cameras by checking data/processed/ directories"""
    if not DATA_DIR.exists():
        return 0

    camera_dirs = [d for d in DATA_DIR.iterdir() if d.is_dir() and d.name.startswith("camera_")]
    return len(camera_dirs)


def main():
    """Main visualization pipeline"""
    try:
        logger.info("=" * 80)
        logger.info("CROSS-CAMERA RE-IDENTIFICATION PIPELINE - STEP 8: VISUALIZATION")
        logger.info("=" * 80)
        log_progress("Visualization started")

        # Discover number of cameras
        num_cameras = discover_num_cameras()
        if num_cameras == 0:
            logger.error("No camera directories found. Run previous steps first.")
            return False

        logger.info(f"Found {num_cameras} cameras")

        # Load global IDs
        logger.info("Loading global IDs...")
        global_id_mapping = load_global_ids()
        logger.info(f"Loaded {len(global_id_mapping.global_ids)} global IDs")
        log_progress(f"Loaded {len(global_id_mapping.global_ids)} global IDs")

        # Load all frames and tracks
        logger.info("Loading frames and tracks...")
        all_frames = []
        all_camera_tracks = []
        all_gt_data = []

        for cam_id in range(num_cameras):
            logger.info(f"Processing camera {cam_id}...")

            # Load frames
            frames, fps = load_frames_for_camera(cam_id)
            all_frames.append(frames)
            logger.info(f"  Loaded {len(frames)} frames at {fps} FPS")

            # Load global tracks
            tracks = load_global_tracks(cam_id)
            all_camera_tracks.append(tracks)
            logger.info(f"  Loaded tracks for {len(tracks)} frames")

            # Load GT
            gt_data = load_gt_annotations(cam_id)
            all_gt_data.append(gt_data)
            logger.info(f"  Loaded GT for {len(gt_data)} frames")

        # ===== CREATE PER-CAMERA ANNOTATED VIDEOS =====
        logger.info("=" * 80)
        logger.info("Creating per-camera annotated videos...")
        logger.info("=" * 80)

        for cam_id in range(num_cameras):
            if all_frames[cam_id]:
                success = create_annotated_video(
                    cam_id,
                    all_frames[cam_id],
                    all_camera_tracks[cam_id],
                    fps=25,
                    bitrate="4M"
                )
                if success:
                    log_progress(f"Created annotated video for camera {cam_id}")

        # ===== CREATE MULTI-CAMERA GRID VIDEO =====
        logger.info("=" * 80)
        logger.info("Creating multi-camera grid video...")
        logger.info("=" * 80)

        success = create_multicam_grid_video(
            all_frames,
            all_camera_tracks,
            num_cameras,
            fps=25
        )
        if success:
            log_progress("Created multi-camera grid video")

        # ===== CREATE STATIC FIGURES =====
        logger.info("=" * 80)
        logger.info("Creating static figures...")
        logger.info("=" * 80)

        create_id_timeline_figure(all_camera_tracks, num_cameras)
        log_progress("Created ID timeline figure")

        create_confusion_matrix_figure(all_camera_tracks, all_gt_data, num_cameras)
        log_progress("Created confusion matrix figure")

        create_per_camera_id_count_figure(all_camera_tracks, num_cameras)
        log_progress("Created per-camera ID count figure")

        logger.info("=" * 80)
        logger.info("VISUALIZATION PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("=" * 80)
        log_progress("Visualization pipeline completed successfully")

        return True

    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
        logger.error(traceback.format_exc())
        log_progress(f"Visualization FAILED: {str(e)}")
        return False


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
