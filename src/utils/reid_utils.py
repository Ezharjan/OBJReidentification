"""
ReID-specific Utilities for Cross-Camera Re-Identification Pipeline.

Provides distance metrics, affinity matrix computation, temporal/spatial feasibility
scores, clustering, and visualization helpers for re-identification tasks.
"""

import logging
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path


# ==============================================================================
# DISTANCE METRICS
# ==============================================================================


def l2_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    L2-normalize a vector.

    Args:
        vec: Input vector (1D array)
        eps: Small epsilon to avoid division by zero

    Returns:
        L2-normalized vector

    Raises:
        ValueError: If vec is not 1D
    """
    if vec.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {vec.shape}")

    norm = np.linalg.norm(vec) + eps
    return vec / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.

    Handles zero vectors gracefully by returning 0.

    Args:
        a: Vector 1 (1D array)
        b: Vector 2 (1D array)

    Returns:
        Cosine similarity in range [-1, 1]. Returns 0 for zero vectors.

    Raises:
        ValueError: If vectors have different lengths or wrong dimensions
    """
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Both inputs must be 1D vectors")

    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")

    # Handle zero vectors
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0

    return float(np.dot(a, b) / (norm_a * norm_b))


def cosine_distance_matrix(
    embeddings_a: np.ndarray,
    embeddings_b: np.ndarray
) -> np.ndarray:
    """
    Compute pairwise cosine distance matrix between two embedding sets.

    Distance = 1 - similarity.

    Args:
        embeddings_a: (N, D) array of embeddings
        embeddings_b: (M, D) array of embeddings

    Returns:
        (N, M) distance matrix in range [0, 2]

    Raises:
        ValueError: If embeddings have mismatched dimensions
    """
    if embeddings_a.ndim != 2 or embeddings_b.ndim != 2:
        raise ValueError("Both inputs must be 2D arrays")

    if embeddings_a.shape[1] != embeddings_b.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: {embeddings_a.shape[1]} vs "
            f"{embeddings_b.shape[1]}"
        )

    # L2-normalize
    a_norm = embeddings_a / (np.linalg.norm(embeddings_a, axis=1, keepdims=True) + 1e-8)
    b_norm = embeddings_b / (np.linalg.norm(embeddings_b, axis=1, keepdims=True) + 1e-8)

    # Cosine similarity via dot product
    similarity = np.dot(a_norm, b_norm.T)  # (N, M)

    # Clip to handle numerical errors
    similarity = np.clip(similarity, -1.0, 1.0)

    # Convert to distance
    distance = 1.0 - similarity

    return distance


# ==============================================================================
# TRACK EMBEDDING AGGREGATION
# ==============================================================================


def compute_track_mean_embedding(
    embeddings_list: List[np.ndarray]
) -> np.ndarray:
    """
    Compute mean embedding for a track using robust median aggregation.

    Computes median (rather than mean) across embeddings, then L2-normalizes.

    Args:
        embeddings_list: List of embeddings (each a 1D array)

    Returns:
        Mean embedding (1D array, L2-normalized)

    Raises:
        ValueError: If list is empty or embeddings have mismatched shapes
    """
    if not embeddings_list:
        raise ValueError("Empty embeddings list")

    # Stack and validate
    embeddings = np.array(embeddings_list)

    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {embeddings.shape}")

    if not np.all(np.isfinite(embeddings)):
        logging.warning("Embeddings contain NaN or Inf, cleaning...")
        embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)

    # Compute median across embeddings (robust to outliers)
    mean_emb = np.median(embeddings, axis=0)

    # L2-normalize
    mean_emb = l2_normalize(mean_emb)

    return mean_emb


def compute_track_timeseries(
    embeddings_list: List[np.ndarray],
    timestamps: List[float],
    fps: float = 30.0
) -> Dict[int, np.ndarray]:
    """
    Create a time-binned embedding series for a track.

    Bins embeddings by second and computes median within each bin.

    Args:
        embeddings_list: List of embeddings (each a 1D array)
        timestamps: List of timestamps (frame numbers or seconds)
        fps: Frames per second (used if timestamps are frame indices)

    Returns:
        Dict mapping second (int) to median embedding (L2-normalized)

    Raises:
        ValueError: If lengths don't match or lists are empty
    """
    if not embeddings_list or not timestamps:
        raise ValueError("Empty embeddings or timestamps list")

    if len(embeddings_list) != len(timestamps):
        raise ValueError(
            f"Length mismatch: {len(embeddings_list)} embeddings vs "
            f"{len(timestamps)} timestamps"
        )

    # Convert frame indices to seconds if needed
    ts_seconds = []
    for ts in timestamps:
        if ts > 1e6:  # Likely frame index (very large number)
            ts_seconds.append(ts / fps)
        else:
            ts_seconds.append(ts)

    # Group by second
    timeseries = {}
    for emb, ts in zip(embeddings_list, ts_seconds):
        second = int(ts)
        if second not in timeseries:
            timeseries[second] = []
        timeseries[second].append(emb)

    # Compute median for each second
    result = {}
    for second, embs in timeseries.items():
        result[second] = compute_track_mean_embedding(embs)

    return result


# ==============================================================================
# AFFINITY MATRIX & FEASIBILITY
# ==============================================================================


def temporal_feasibility(
    t_i: Dict[str, any],
    t_j: Dict[str, any],
    max_gap_seconds: float = 60.0
) -> float:
    """
    Compute temporal feasibility score for two tracklets.

    Returns 1.0 if time gap is within max_gap, 0.0 otherwise.

    Args:
        t_i: Tracklet dict with keys: "start_frame", "end_frame", "camera"
        t_j: Tracklet dict with same keys
        max_gap_seconds: Maximum temporal gap in seconds (default 60s)

    Returns:
        Feasibility score in [0, 1]
    """
    # If same camera, always infeasible (tracks are within-camera only)
    if t_i.get("camera") == t_j.get("camera"):
        return 0.0

    start_i = t_i.get("start_frame", 0)
    end_i = t_i.get("end_frame", 0)
    start_j = t_j.get("start_frame", 0)
    end_j = t_j.get("end_frame", 0)

    # Compute time gap (in frames)
    if end_i < start_j:
        gap_frames = start_j - end_i
    elif end_j < start_i:
        gap_frames = start_i - end_j
    else:
        # Overlapping time ranges (infeasible for cross-camera)
        return 0.0

    # Convert to seconds (assuming 30 FPS)
    fps = 30.0
    gap_seconds = gap_frames / fps

    # Linear decay
    if gap_seconds <= max_gap_seconds:
        return 1.0 - (gap_seconds / max_gap_seconds)

    return 0.0


def spatial_feasibility(
    t_i: Dict[str, any],
    t_j: Dict[str, any],
    homographies: Optional[Dict[str, np.ndarray]] = None
) -> float:
    """
    Compute spatial feasibility score for two tracklets using homographies.

    Checks if the exit location of t_i can be projected to the entry
    location of t_j via homography transformation.

    Args:
        t_i: Tracklet dict with keys: "camera", "exit_bbox" (x,y,w,h)
        t_j: Tracklet dict with keys: "camera", "entry_bbox" (x,y,w,h)
        homographies: Dict mapping (cam_i, cam_j) to homography matrix

    Returns:
        Feasibility score in [0, 1]. Returns 0.5 if homographies unavailable.
    """
    cam_i = t_i.get("camera")
    cam_j = t_j.get("camera")

    if cam_i == cam_j:
        return 0.0  # Within-camera, not applicable

    # Default if homographies unavailable
    if homographies is None:
        return 0.5

    key = (cam_i, cam_j)
    if key not in homographies:
        logging.warning(f"No homography for {key}")
        return 0.5

    H = homographies[key]

    # Extract exit and entry points (center of bboxes)
    exit_bbox = t_i.get("exit_bbox", [0, 0, 0, 0])
    entry_bbox = t_j.get("entry_bbox", [0, 0, 0, 0])

    exit_x = exit_bbox[0] + exit_bbox[2] / 2
    exit_y = exit_bbox[1] + exit_bbox[3] / 2
    entry_x = entry_bbox[0] + entry_bbox[2] / 2
    entry_y = entry_bbox[1] + entry_bbox[3] / 2

    # Project exit point
    point = np.array([exit_x, exit_y, 1.0])
    projected = H @ point
    proj_x = projected[0] / (projected[2] + 1e-8)
    proj_y = projected[1] / (projected[2] + 1e-8)

    # Compute distance
    distance = np.sqrt((proj_x - entry_x) ** 2 + (proj_y - entry_y) ** 2)

    # Convert to score (closer = higher score)
    score = np.exp(-distance / 100.0)  # Exponential decay with scale=100px

    return float(score)


def build_affinity_matrix(
    tracklets: List[Dict[str, any]],
    embeddings: Optional[Dict[int, np.ndarray]] = None,
    weights: Tuple[float, float, float] = (0.7, 0.2, 0.1),
    homographies: Optional[Dict[str, np.ndarray]] = None
) -> np.ndarray:
    """
    Build affinity matrix for tracklet matching across cameras.

    Combines three scores:
    1. Appearance (cosine distance) - weight[0]
    2. Temporal feasibility - weight[1]
    3. Spatial feasibility - weight[2]

    Args:
        tracklets: List of tracklet dicts
        embeddings: Dict mapping tracklet_id to embedding (1D array)
        weights: (appearance_weight, temporal_weight, spatial_weight)
        homographies: Dict mapping (cam_i, cam_j) to homography matrix

    Returns:
        (N, N) affinity matrix where higher = better match
        Diagonal is 0 (self-matching not allowed)

    Raises:
        ValueError: If tracklets list is empty
    """
    if not tracklets:
        raise ValueError("Empty tracklets list")

    n = len(tracklets)
    affinity = np.zeros((n, n))

    if embeddings is None:
        embeddings = {}

    w_app, w_temp, w_spat = weights

    for i in range(n):
        for j in range(i + 1, n):
            if tracklets[i].get("camera") == tracklets[j].get("camera"):
                # Within-camera pair, skip
                continue

            # Appearance score (1 - cosine_distance)
            emb_i = embeddings.get(i, np.random.rand(128))  # Default if missing
            emb_j = embeddings.get(j, np.random.rand(128))
            dist = cosine_similarity(emb_i, emb_j)
            appearance_score = dist  # Already in [-1, 1], rescale if needed

            # Temporal feasibility
            temporal_score = temporal_feasibility(tracklets[i], tracklets[j])

            # Spatial feasibility
            spatial_score = spatial_feasibility(
                tracklets[i], tracklets[j],
                homographies=homographies
            )

            # Weighted combination
            affinity[i, j] = (
                w_app * appearance_score +
                w_temp * temporal_score +
                w_spat * spatial_score
            )
            affinity[j, i] = affinity[i, j]  # Symmetric

    return affinity


# ==============================================================================
# CLUSTERING
# ==============================================================================


def constrained_clustering(
    affinity_matrix: np.ndarray,
    tracklets: List[Dict[str, any]],
    threshold: float = 0.5
) -> List[List[int]]:
    """
    Cluster tracklets using affinity matrix with within-camera constraint.

    Uses greedy agglomerative clustering: repeatedly merge highest-affinity pairs.

    Args:
        affinity_matrix: (N, N) affinity matrix
        tracklets: List of tracklet dicts
        threshold: Affinity threshold for merging

    Returns:
        List of clusters, each cluster is a list of tracklet indices.
    """
    n = len(tracklets)

    if n == 0:
        return []

    # Initialize: each tracklet is its own cluster
    clusters = [[i] for i in range(n)]

    # Greedy agglomerative clustering
    changed = True
    while changed:
        changed = False
        best_score = threshold
        best_i, best_j = -1, -1

        # Find highest-affinity pair
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                cluster_i = clusters[i]
                cluster_j = clusters[j]

                # Check if within-camera (if so, skip)
                cam_i = tracklets[cluster_i[0]].get("camera")
                cam_j = tracklets[cluster_j[0]].get("camera")

                if cam_i == cam_j:
                    continue

                # Compute average affinity between clusters
                score = 0.0
                count = 0
                for ti in cluster_i:
                    for tj in cluster_j:
                        if ti != tj:
                            score += affinity_matrix[ti, tj]
                            count += 1

                if count > 0:
                    score /= count

                if score > best_score:
                    best_score = score
                    best_i, best_j = i, j
                    changed = True

        # Merge best pair
        if best_i != -1:
            clusters[best_i].extend(clusters[best_j])
            clusters.pop(best_j)

    return clusters


# ==============================================================================
# VISUALIZATION HELPER
# ==============================================================================


def golden_ratio_color(global_id: int) -> Tuple[int, int, int]:
    """
    Generate a deterministic RGB color based on global ID using golden ratio.

    Produces well-distributed, distinct colors for different IDs.

    Args:
        global_id: Global track ID (int)

    Returns:
        (B, G, R) tuple for OpenCV (uint8)
    """
    # Golden ratio
    phi = 0.618033988749895

    # Use ID as seed for hue
    hue = (global_id * phi) % 1.0  # Map to [0, 1]

    # Convert HSV to RGB
    h = hue * 360.0
    s = 0.7  # Saturation
    v = 0.95  # Value

    c = v * s
    x = c * (1 - abs((h / 60.0) % 2 - 1))
    m = v - c

    if 0 <= h < 60:
        r, g, b = c, x, 0
    elif 60 <= h < 120:
        r, g, b = x, c, 0
    elif 120 <= h < 180:
        r, g, b = 0, c, x
    elif 180 <= h < 240:
        r, g, b = 0, x, c
    elif 240 <= h < 300:
        r, g, b = x, 0, c
    else:
        r, g, b = c, 0, x

    # Scale to [0, 255]
    r = int((r + m) * 255)
    g = int((g + m) * 255)
    b = int((b + m) * 255)

    # Return in BGR order (OpenCV standard)
    return (b, g, r)
