"""
Visualization Utilities for Cross-Camera Re-Identification Pipeline.

Provides functions for drawing bounding boxes, trails, legends, and generating
plots for evaluation and visualization.
"""

import logging
import subprocess
import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple, Callable, Optional, Dict
import matplotlib.pyplot as plt
import matplotlib
from collections import Counter

matplotlib.use('Agg')  # Use non-interactive backend


# ==============================================================================
# DRAWING PRIMITIVES
# ==============================================================================


def draw_bbox(
    frame: np.ndarray,
    x: float,
    y: float,
    w: float,
    h: float,
    color: Tuple[int, int, int],
    label: str = "",
    thickness: int = 2
) -> np.ndarray:
    """
    Draw bounding box on frame with optional label.

    Args:
        frame: Input frame (BGR)
        x, y, w, h: Bounding box in (x, y, width, height) format
        color: (B, G, R) color tuple
        label: Optional text label
        thickness: Line thickness

    Returns:
        Modified frame
    """
    x, y, w, h = int(x), int(y), int(w), int(h)
    x2 = x + w
    y2 = y + h

    # Draw rectangle
    cv2.rectangle(frame, (x, y), (x2, y2), color, thickness)

    # Draw label if provided
    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        text_size = cv2.getTextSize(label, font, font_scale, font_thickness)[0]

        # Background for text
        text_x = x
        text_y = y - 5
        cv2.rectangle(
            frame,
            (text_x, text_y - text_size[1] - 5),
            (text_x + text_size[0] + 5, text_y),
            color,
            -1  # filled
        )

        # Text
        cv2.putText(
            frame,
            label,
            (text_x + 2, text_y - 3),
            font,
            font_scale,
            (255, 255, 255),  # White text
            font_thickness
        )

    return frame


def draw_trail(
    frame: np.ndarray,
    centroids: List[Tuple[float, float]],
    color: Tuple[int, int, int],
    max_points: int = 30
) -> np.ndarray:
    """
    Draw a fading trail of centroids on the frame.

    Latest point is brightest, older points fade to gray.

    Args:
        frame: Input frame (BGR)
        centroids: List of (x, y) centroids in order
        color: (B, G, R) color for recent points
        max_points: Maximum trail length

    Returns:
        Modified frame
    """
    if len(centroids) < 2:
        return frame

    # Keep only recent points
    centroids = centroids[-max_points:]

    # Draw trail with fading alpha
    for i in range(len(centroids) - 1):
        alpha = (i + 1) / len(centroids)  # Fade from old to new

        pt1 = (int(centroids[i][0]), int(centroids[i][1]))
        pt2 = (int(centroids[i + 1][0]), int(centroids[i + 1][1]))

        # Blend color: fade to gray
        faded_color = tuple(int(c * alpha + 128 * (1 - alpha)) for c in color)

        thickness = max(1, int(2 * alpha))
        cv2.line(frame, pt1, pt2, faded_color, thickness)

    # Draw newest point as circle
    latest = (int(centroids[-1][0]), int(centroids[-1][1]))
    cv2.circle(frame, latest, 3, color, -1)

    return frame


def draw_dashed_line(
    frame: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_length: int = 10
) -> np.ndarray:
    """
    Draw a dashed line on the frame.

    Args:
        frame: Input frame (BGR)
        pt1: Starting point (x1, y1)
        pt2: Ending point (x2, y2)
        color: (B, G, R) color
        thickness: Line thickness
        dash_length: Length of each dash segment

    Returns:
        Modified frame
    """
    x1, y1 = pt1
    x2, y2 = pt2

    # Total distance
    dist = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    if dist == 0:
        return frame

    # Unit direction
    ux = (x2 - x1) / dist
    uy = (y2 - y1) / dist

    # Draw dashes
    t = 0
    while t < dist:
        # Start of dash
        sx = int(x1 + ux * t)
        sy = int(y1 + uy * t)

        # End of dash
        t_end = min(t + dash_length, dist)
        ex = int(x1 + ux * t_end)
        ey = int(y1 + uy * t_end)

        cv2.line(frame, (sx, sy), (ex, ey), color, thickness)

        # Skip to next dash
        t += 2 * dash_length

    return frame


# ==============================================================================
# MULTI-CAMERA LAYOUT
# ==============================================================================


def create_grid_layout(
    frames_list: List[np.ndarray],
    grid_cols: int = 2
) -> np.ndarray:
    """
    Create a grid layout combining multiple frames.

    Resizes frames to fit in a grid and pads as needed.

    Args:
        frames_list: List of frames (BGR)
        grid_cols: Number of columns in grid

    Returns:
        Combined frame with all cameras in grid layout
    """
    if not frames_list:
        return np.zeros((480, 640, 3), dtype=np.uint8)

    n_frames = len(frames_list)
    grid_rows = (n_frames + grid_cols - 1) // grid_cols

    # Determine target size (based on first frame)
    h, w = frames_list[0].shape[:2]

    # Create grid
    grid = np.zeros(
        (grid_rows * h, grid_cols * w, 3),
        dtype=np.uint8
    )

    for idx, frame in enumerate(frames_list):
        row = idx // grid_cols
        col = idx % grid_cols

        # Resize to fit
        resized = cv2.resize(frame, (w, h))

        # Place in grid
        y1 = row * h
        y2 = y1 + h
        x1 = col * w
        x2 = x1 + w

        grid[y1:y2, x1:x2] = resized

    return grid


def add_legend_strip(
    frame: np.ndarray,
    active_ids: List[int],
    color_fn: Callable[[int], Tuple[int, int, int]],
    strip_height: int = 40
) -> np.ndarray:
    """
    Add a legend strip at the bottom showing active track IDs and colors.

    Args:
        frame: Input frame (BGR)
        active_ids: List of active global IDs
        color_fn: Function mapping ID to (B, G, R) color
        strip_height: Height of legend strip

    Returns:
        Frame with legend added at bottom
    """
    h, w = frame.shape[:2]

    # Create legend strip
    legend = np.ones((strip_height, w, 3), dtype=np.uint8) * 240  # Light gray bg

    if active_ids:
        # Sort by ID for consistent display
        active_ids = sorted(active_ids)

        # Distribute IDs across width
        box_width = max(40, w // len(active_ids))

        for idx, gid in enumerate(active_ids):
            x_start = idx * box_width
            x_end = min(x_start + box_width, w)
            color = color_fn(gid)

            # Color box
            cv2.rectangle(legend, (x_start, 5), (x_end - 2, strip_height - 5), color, -1)

            # ID text
            text = f"ID:{gid}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.4
            font_thickness = 1
            text_size = cv2.getTextSize(text, font, font_scale, font_thickness)[0]

            text_x = x_start + 2
            text_y = (strip_height + text_size[1]) // 2

            cv2.putText(
                legend,
                text,
                (text_x, text_y),
                font,
                font_scale,
                (0, 0, 0),  # Black text
                font_thickness
            )

    # Concatenate frame + legend
    return np.vstack([frame, legend])


# ==============================================================================
# PLOTTING & REPORTS
# ==============================================================================


def make_timeline_plot(
    tracks_by_cam: Dict[int, List[Tuple]],
    global_ids: Dict[int, int],
    save_path: Path
) -> None:
    """
    Create a timeline plot showing track presence across cameras.

    X-axis: frame number, Y-axis: camera, color: global ID.

    Args:
        tracks_by_cam: Dict mapping cam_id to list of (frame, id, ...) tuples
        global_ids: Dict mapping (cam_id, local_id) to global_id
        save_path: Output path for plot

    Returns:
        None
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 6))

    colors = plt.cm.tab20(np.linspace(0, 1, 20))

    for cam_id, tracks in sorted(tracks_by_cam.items()):
        if not tracks:
            continue

        frames = [t[0] for t in tracks]
        track_ids = [t[1] for t in tracks]

        # Map to global IDs
        global_track_ids = [
            global_ids.get((cam_id, tid), tid) for tid in track_ids
        ]

        # Plot
        for i, (frame, track_id, g_id) in enumerate(zip(frames, track_ids, global_track_ids)):
            color_idx = g_id % 20
            ax.scatter(frame, cam_id, c=[colors[color_idx]], s=50, marker='o')

    ax.set_xlabel('Frame Number')
    ax.set_ylabel('Camera ID')
    ax.set_title('Track Timeline Across Cameras')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()

    logging.info(f"Saved timeline plot to {save_path}")


def make_confusion_matrix(
    gt_ids: List[int],
    pred_ids: List[int],
    save_path: Path
) -> None:
    """
    Create confusion matrix for ID assignment.

    Args:
        gt_ids: Ground truth IDs
        pred_ids: Predicted IDs
        save_path: Output path for plot

    Returns:
        None
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if len(gt_ids) != len(pred_ids):
        logging.error("GT and prediction length mismatch")
        return

    # Unique IDs
    unique_ids = sorted(set(gt_ids) | set(pred_ids))
    n_ids = len(unique_ids)

    # Build confusion matrix
    confusion = np.zeros((n_ids, n_ids))
    id_to_idx = {gid: i for i, gid in enumerate(unique_ids)}

    for gt, pred in zip(gt_ids, pred_ids):
        gt_idx = id_to_idx[gt]
        pred_idx = id_to_idx[pred]
        confusion[gt_idx, pred_idx] += 1

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(confusion, cmap='Blues', aspect='auto')

    ax.set_xticks(range(n_ids))
    ax.set_yticks(range(n_ids))
    ax.set_xticklabels(unique_ids, rotation=45)
    ax.set_yticklabels(unique_ids)

    ax.set_xlabel('Predicted ID')
    ax.set_ylabel('Ground Truth ID')
    ax.set_title('ID Assignment Confusion Matrix')

    # Add colorbar
    plt.colorbar(im, ax=ax)

    # Add counts
    for i in range(n_ids):
        for j in range(n_ids):
            count = int(confusion[i, j])
            if count > 0:
                ax.text(j, i, str(count), ha='center', va='center', color='red')

    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()

    logging.info(f"Saved confusion matrix to {save_path}")


def make_cluster_histogram(
    cluster_sizes: List[int],
    save_path: Path
) -> None:
    """
    Create histogram of cluster sizes.

    Args:
        cluster_sizes: List of cluster sizes
        save_path: Output path for plot

    Returns:
        None
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if not cluster_sizes:
        logging.warning("Empty cluster sizes list")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(cluster_sizes, bins=20, edgecolor='black', alpha=0.7)

    ax.set_xlabel('Cluster Size (# Tracklets)')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Cluster Sizes')
    ax.grid(True, alpha=0.3, axis='y')

    # Add statistics
    mean_size = np.mean(cluster_sizes)
    median_size = np.median(cluster_sizes)
    ax.axvline(mean_size, color='red', linestyle='--', label=f'Mean: {mean_size:.1f}')
    ax.axvline(median_size, color='green', linestyle='--', label=f'Median: {median_size:.1f}')
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()

    logging.info(f"Saved cluster histogram to {save_path}")


def make_per_camera_bar_chart(
    cam_id_counts: Dict[int, int],
    save_path: Path
) -> None:
    """
    Create bar chart showing number of track IDs per camera.

    Args:
        cam_id_counts: Dict mapping camera_id to count of unique IDs
        save_path: Output path for plot

    Returns:
        None
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if not cam_id_counts:
        logging.warning("Empty camera ID counts")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    cameras = sorted(cam_id_counts.keys())
    counts = [cam_id_counts[c] for c in cameras]

    bars = ax.bar([f"Camera {c}" for c in cameras], counts, color='steelblue', edgecolor='black')

    # Add count labels on bars
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
                f'{int(count)}',
                ha='center', va='bottom', fontsize=10)

    ax.set_ylabel('Number of Unique Track IDs')
    ax.set_title('Track ID Counts per Camera')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()

    logging.info(f"Saved per-camera bar chart to {save_path}")


# ==============================================================================
# VIDEO ENCODING
# ==============================================================================


def ffmpeg_encode(
    input_pattern_or_frames: any,
    output_path: Path,
    fps: float = 30.0,
    bitrate: str = '4M',
    codec: str = 'libx264',
    preset: str = 'fast'
) -> None:
    """
    Encode frames or image sequence to MP4 video using FFmpeg.

    Args:
        input_pattern_or_frames: Either a file pattern string (e.g., 'frame_%06d.png')
                                 or a list/array of frames
        output_path: Output video path
        fps: Frames per second
        bitrate: Bitrate (e.g., '4M' for 4 Mbps)
        codec: Video codec (default 'libx264')
        preset: Encoding preset ('ultrafast', 'fast', 'medium', 'slow')

    Returns:
        None

    Raises:
        RuntimeError: If FFmpeg fails
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        if isinstance(input_pattern_or_frames, (list, np.ndarray)):
            # Handle frame array: write to temp directory
            temp_dir = output_path.parent / f"{output_path.stem}_frames"
            temp_dir.mkdir(exist_ok=True)

            for i, frame in enumerate(input_pattern_or_frames):
                frame_path = temp_dir / f"frame_{i:06d}.png"
                cv2.imwrite(str(frame_path), frame)

            input_pattern = str(temp_dir / "frame_%06d.png")
        else:
            # Use provided pattern
            input_pattern = str(input_pattern_or_frames)

        # Build FFmpeg command
        cmd = [
            'ffmpeg',
            '-y',  # Overwrite output
            '-framerate', str(fps),
            '-i', input_pattern,
            '-c:v', codec,
            '-preset', preset,
            '-b:v', bitrate,
            '-pix_fmt', 'yuv420p',  # Compatible with most players
            str(output_path)
        ]

        logging.info(f"Running FFmpeg: {' '.join(cmd)}")

        result = subprocess.run(cmd, capture_output=True, text=True, check=True)

        logging.info(f"Encoded video saved to {output_path}")

    except subprocess.CalledProcessError as e:
        logging.error(f"FFmpeg error: {e.stderr}")
        raise RuntimeError(f"FFmpeg encoding failed") from e

    except Exception as e:
        logging.error(f"Error encoding video: {e}")
        raise
