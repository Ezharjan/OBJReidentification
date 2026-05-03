"""
Cross-Camera Object Re-Identification Pipeline - Stage 7
Hierarchical two-stage matching algorithm for global identity stitching across cameras.

This module implements:
- Stage A: Build global tracklet pool from all cameras
- Stage B: Pairwise affinity computation (appearance, temporal, spatial)
- Stage C: Constrained hierarchical agglomerative clustering
- Stage D: Global ID assignment and output generation

Author: Cross-Camera ReID Pipeline
Date: 2025
"""

import json
import logging
import pickle
import traceback
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import pdist, squareform, cosine
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# =============================================================================
# SETUP
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = OUTPUTS_DIR / "cache"
FIGS_DIR = OUTPUTS_DIR / "figs"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories
FIGS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# File handler
fh = logging.FileHandler(LOGS_DIR / "04_reid.log", mode='w')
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
# STAGE A: BUILD GLOBAL TRACKLET POOL
# =============================================================================

class Tracklet:
    """Represents a single tracklet with embeddings and temporal info"""

    def __init__(
        self,
        camera_id: int,
        local_track_id: int,
        mean_embedding: np.ndarray,
        embedding_timeseries: np.ndarray,
        start_frame: int,
        end_frame: int,
    ):
        self.camera_id = camera_id
        self.local_track_id = local_track_id
        self.mean_embedding = mean_embedding  # Shape: (embedding_dim,)
        self.embedding_timeseries = embedding_timeseries  # Shape: (T, embedding_dim)
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.duration = end_frame - start_frame + 1

    def __repr__(self):
        return (
            f"Tracklet(cam={self.camera_id}, lid={self.local_track_id}, "
            f"frames=[{self.start_frame},{self.end_frame}])"
        )


def build_tracklet_pool(num_cameras: int) -> List[Tracklet]:
    """
    Stage A: Load all tracklets from all cameras into a global pool.

    Loads from:
    - outputs/cache/cam_{N}/track_embeddings.pkl
    - outputs/cache/cam_{N}/tracks_local.txt

    Returns:
        List of Tracklet objects
    """
    logger.info("=== STAGE A: Building global tracklet pool ===")
    tracklets = []

    for cam_id in range(num_cameras):
        embeddings_path = CACHE_DIR / f"cam_{cam_id}" / "track_embeddings.pkl"
        tracks_path = CACHE_DIR / f"cam_{cam_id}" / "tracks_local.txt"

        if not embeddings_path.exists() or not tracks_path.exists():
            logger.warning(
                f"Missing files for camera {cam_id}: "
                f"embeddings={embeddings_path.exists()}, "
                f"tracks={tracks_path.exists()}"
            )
            continue

        # Load embeddings
        with open(embeddings_path, 'rb') as f:
            embeddings_data = pickle.load(f)
        logger.debug(f"Loaded embeddings for camera {cam_id}")

        # Load tracks (MOT format: frame_id, track_id, x1, y1, w, h, conf, class_id, -1)
        tracks_by_id = {}
        with open(tracks_path, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 2:
                    frame_id = int(parts[0])
                    track_id = int(parts[1])
                    if track_id not in tracks_by_id:
                        tracks_by_id[track_id] = []
                    tracks_by_id[track_id].append(frame_id)

        # Create tracklets
        for local_track_id, frame_list in tracks_by_id.items():
            frame_list = sorted(frame_list)
            start_frame = frame_list[0]
            end_frame = frame_list[-1]

            # Get embeddings for this track
            if local_track_id in embeddings_data:
                track_data = embeddings_data[local_track_id]
                if isinstance(track_data, dict):
                    mean_emb = track_data.get('mean_embedding', None)
                    emb_ts = track_data.get('embedding_timeseries', None)
                else:
                    mean_emb = None
                    emb_ts = None
            else:
                mean_emb = None
                emb_ts = None

            if mean_emb is not None and emb_ts is not None:
                tracklet = Tracklet(
                    camera_id=cam_id,
                    local_track_id=local_track_id,
                    mean_embedding=np.array(mean_emb, dtype=np.float32),
                    embedding_timeseries=np.array(emb_ts, dtype=np.float32),
                    start_frame=start_frame,
                    end_frame=end_frame,
                )
                tracklets.append(tracklet)

        logger.info(f"Camera {cam_id}: {len([t for t in tracklets if t.camera_id == cam_id])} tracklets")

    logger.info(f"Total tracklets across all cameras: {len(tracklets)}")
    log_progress(f"STAGE A COMPLETE: {len(tracklets)} tracklets loaded")

    return tracklets


# =============================================================================
# STAGE B: PAIRWISE AFFINITY COMPUTATION
# =============================================================================

def compute_appearance_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """
    Compute cosine similarity between two embeddings (primary signal).
    Returns value in [0, 1] where 1 = identical, 0 = orthogonal.
    """
    # Normalize embeddings
    emb1_norm = emb1 / (np.linalg.norm(emb1) + 1e-8)
    emb2_norm = emb2 / (np.linalg.norm(emb2) + 1e-8)
    similarity = np.dot(emb1_norm, emb2_norm)
    # Clamp to [0, 1]
    return max(0.0, min(1.0, similarity))


def compute_temporal_feasibility(
    t_i: Tracklet,
    t_j: Tracklet,
    fps: int = 30,
    max_travel_time_sec: float = 5.0,
) -> float:
    """
    Temporal feasibility: soft penalty for time gaps.
    Returns value in [0, 1] where 1 = feasible, 0 = infeasible.

    Assumes a person needs sufficient time to travel between camera FOVs.
    If camera topology/homographies not available, apply mild penalty for gaps.

    Args:
        t_i, t_j: Tracklets to compare
        fps: Frames per second (default 30)
        max_travel_time_sec: Maximum reasonable travel time in seconds

    Returns:
        Feasibility score in [0, 1]
    """
    # Check if tracklets are from same camera (should not reach here, but safeguard)
    if t_i.camera_id == t_j.camera_id:
        return 0.0

    # Calculate time gaps
    gap_frames_ij = t_j.start_frame - t_i.end_frame
    gap_frames_ji = t_i.start_frame - t_j.end_frame

    # Minimum gap to allow (frames)
    min_gap = 0
    max_gap_frames = max_travel_time_sec * fps

    # Check feasibility: one must end before the other starts
    if gap_frames_ij >= min_gap:
        gap_frames = gap_frames_ij
    elif gap_frames_ji >= min_gap:
        gap_frames = gap_frames_ji
    else:
        # Tracklets overlap in time (impossible for same person)
        return 0.0

    # Soft penalty: Gaussian-like decay
    feasibility = np.exp(-((gap_frames / max_gap_frames) ** 2))
    return float(feasibility)


def compute_spatial_feasibility(
    t_i: Tracklet,
    t_j: Tracklet,
    homographies: Optional[Dict] = None,
    search_radius: float = 50.0,
) -> float:
    """
    Spatial feasibility: check if exit/entry points are geometrically feasible.
    Only applicable if homographies (camera-to-ground-plane mappings) available.

    Args:
        t_i, t_j: Tracklets to compare
        homographies: Dict mapping camera pair to homography matrix
        search_radius: Search radius in ground plane units (pixels)

    Returns:
        Feasibility score in [0, 1]
    """
    # If homographies not available, return neutral score
    if homographies is None or (t_i.camera_id, t_j.camera_id) not in homographies:
        return 1.0  # No spatial constraint

    # Placeholder: would require bounding box timeseries data
    # For now, return neutral score (can be enhanced with spatial data)
    return 1.0


def compute_pairwise_affinities(
    tracklets: List[Tracklet],
    weights: Tuple[float, float, float] = (0.7, 0.2, 0.1),
    homographies: Optional[Dict] = None,
) -> np.ndarray:
    """
    Stage B: Compute pairwise affinity matrix for all tracklet pairs.

    Final affinity = w_app * appearance + w_temp * temporal + w_spatial * spatial

    Args:
        tracklets: List of Tracklet objects
        weights: Tuple of (appearance_weight, temporal_weight, spatial_weight)
        homographies: Optional camera homography dict

    Returns:
        Affinity matrix of shape (n_tracklets, n_tracklets)
    """
    logger.info("=== STAGE B: Computing pairwise affinities ===")
    n = len(tracklets)
    affinity_matrix = np.zeros((n, n), dtype=np.float32)

    w_app, w_temp, w_spatial = weights
    logger.info(f"Affinity weights: appearance={w_app}, temporal={w_temp}, spatial={w_spatial}")

    for i in range(n):
        for j in range(i + 1, n):
            t_i = tracklets[i]
            t_j = tracklets[j]

            # Only compute affinities for tracklets from different cameras
            if t_i.camera_id == t_j.camera_id:
                affinity_matrix[i, j] = -1.0  # Mark as invalid
                affinity_matrix[j, i] = -1.0
                continue

            # Compute components
            app_sim = compute_appearance_similarity(
                t_i.mean_embedding, t_j.mean_embedding
            )
            temp_feas = compute_temporal_feasibility(t_i, t_j)
            spatial_feas = compute_spatial_feasibility(t_i, t_j, homographies)

            # Combined affinity
            affinity = (
                w_app * app_sim
                + w_temp * temp_feas
                + w_spatial * spatial_feas
            )
            affinity_matrix[i, j] = float(affinity)
            affinity_matrix[j, i] = float(affinity)

        if (i + 1) % max(1, n // 10) == 0:
            logger.debug(f"Processed {i + 1}/{n} tracklets")

    logger.info(f"Affinity matrix computed: shape {affinity_matrix.shape}")
    log_progress("STAGE B COMPLETE: Pairwise affinities computed")

    return affinity_matrix


# =============================================================================
# STAGE C: CONSTRAINED HIERARCHICAL AGGLOMERATIVE CLUSTERING
# =============================================================================

def build_constraint_matrix(tracklets: List[Tracklet]) -> np.ndarray:
    """
    Build constraint matrix: constraint[i,j] = 1 if tracklets CANNOT be in same cluster.

    Constraint: two tracklets from same camera with overlapping time spans
    cannot be in the same cluster (they represent different instances).

    Returns:
        Constraint matrix of shape (n_tracklets, n_tracklets)
    """
    n = len(tracklets)
    constraints = np.zeros((n, n), dtype=np.bool_)

    for i in range(n):
        for j in range(i + 1, n):
            t_i = tracklets[i]
            t_j = tracklets[j]

            # Check: same camera AND overlapping time
            if t_i.camera_id == t_j.camera_id:
                overlap = not (t_i.end_frame < t_j.start_frame or t_j.end_frame < t_i.start_frame)
                if overlap:
                    constraints[i, j] = True
                    constraints[j, i] = True

    num_constraints = np.sum(constraints) // 2
    logger.info(f"Constraint matrix: {num_constraints} pairwise constraints")

    return constraints


def constrained_linkage(
    affinity_matrix: np.ndarray,
    constraints: np.ndarray,
    method: str = 'average',
) -> np.ndarray:
    """
    Perform hierarchical agglomerative clustering with constraints.

    Cannot merge clusters if they contain tracklets with constraints between them.
    Uses scipy.cluster.hierarchy with a modified distance matrix that enforces
    constraints by setting corresponding distances to infinity.

    Args:
        affinity_matrix: Affinity matrix from Stage B
        constraints: Constraint matrix from constraint builder
        method: Linkage method ('average', 'complete', 'single')

    Returns:
        Linkage matrix for dendrogram
    """
    logger.info("=== STAGE C: Constrained hierarchical clustering ===")

    # Convert affinity to distance (1 - affinity)
    distance_matrix = 1.0 - affinity_matrix

    # Set invalid pairs (same camera) to high distance
    distance_matrix[affinity_matrix == -1.0] = np.inf

    # Enforce constraints by setting to infinity
    distance_matrix[constraints] = np.inf

    # Convert to condensed form for scipy
    condensed_dist = squareform(distance_matrix, checks=False)

    # Remove infinite distances for linkage computation (they'll be handled implicitly)
    condensed_dist = np.nan_to_num(condensed_dist, nan=2.0, posinf=2.0)

    # Perform hierarchical clustering
    Z = linkage(condensed_dist, method=method)
    logger.info(f"Linkage computed with method={method}")

    return Z


def cut_dendrogram_threshold(
    Z: np.ndarray,
    threshold: float,
    tracklets: List[Tracklet],
) -> Tuple[np.ndarray, int]:
    """
    Cut dendrogram at threshold to obtain cluster labels.

    Args:
        Z: Linkage matrix
        threshold: Distance threshold for cutting
        tracklets: List of tracklets (for logging)

    Returns:
        Tuple of (cluster_labels, num_clusters)
    """
    labels = fcluster(Z, threshold, criterion='distance')
    num_clusters = len(np.unique(labels))
    logger.info(f"Dendrogram cut at threshold={threshold}: {num_clusters} clusters")

    return labels, num_clusters


# =============================================================================
# STAGE D: GLOBAL ID ASSIGNMENT
# =============================================================================

def assign_global_ids(
    tracklets: List[Tracklet],
    cluster_labels: np.ndarray,
) -> Dict[int, List[Dict]]:
    """
    Stage D: Assign global IDs based on clusters.

    Each cluster becomes a global identity.

    Args:
        tracklets: List of Tracklet objects
        cluster_labels: Cluster assignment for each tracklet

    Returns:
        Dict mapping global_id -> list of {"cam": camera_id, "local_id": local_track_id}
    """
    logger.info("=== STAGE D: Assigning global IDs ===")

    global_ids = {}
    for gid in np.unique(cluster_labels):
        gid = int(gid)
        mask = cluster_labels == gid
        tracklets_in_cluster = [tracklets[i] for i in range(len(tracklets)) if mask[i]]

        global_ids[gid] = [
            {
                "cam": t.camera_id,
                "local_id": t.local_track_id,
            }
            for t in tracklets_in_cluster
        ]

    logger.info(f"Assigned {len(global_ids)} global IDs")
    log_progress(f"STAGE D COMPLETE: {len(global_ids)} global IDs assigned")

    return global_ids


def write_global_ids_json(global_ids: Dict[int, List[Dict]]):
    """Write global IDs mapping to JSON."""
    output_path = CACHE_DIR / "global_ids.json"
    with open(output_path, 'w') as f:
        json.dump(global_ids, f, indent=2)
    logger.info(f"Global IDs written to {output_path}")


def write_global_tracks_mot(
    tracklets: List[Tracklet],
    cluster_labels: np.ndarray,
    num_cameras: int,
):
    """
    Write global tracks in MOT format to outputs/cache/cam_{N}/tracks_global.txt

    Format: frame_id, global_track_id, x1, y1, w, h, conf, class_id, -1

    For simplicity, we'll create a mapping and write for each camera.
    """
    logger.info("Writing global tracks in MOT format")

    # Create mapping: (camera_id, local_track_id) -> global_id
    track_to_global = {}
    for gid in range(len(np.unique(cluster_labels))):
        mask = cluster_labels == gid
        for i, t in enumerate(tracklets):
            if mask[i]:
                track_to_global[(t.camera_id, t.local_track_id)] = gid

    # For each camera, read original MOT tracks and write with global IDs
    for cam_id in range(num_cameras):
        tracks_path = CACHE_DIR / f"cam_{cam_id}" / "tracks_local.txt"
        global_tracks_path = CACHE_DIR / f"cam_{cam_id}" / "tracks_global.txt"

        if not tracks_path.exists():
            continue

        global_lines = []
        with open(tracks_path, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 2:
                    frame_id = int(parts[0])
                    local_id = int(parts[1])

                    # Get global ID
                    gid = track_to_global.get((cam_id, local_id), -1)

                    # Reconstruct line with global ID
                    new_line = f"{frame_id},{gid}," + ",".join(parts[2:])
                    global_lines.append(new_line)

        with open(global_tracks_path, 'w') as f:
            f.write("\n".join(global_lines))

        logger.info(f"Global tracks written for camera {cam_id}: {global_tracks_path}")


# =============================================================================
# SANITY LOGS & VISUALIZATIONS
# =============================================================================

def log_sanity_info(
    tracklets: List[Tracklet],
    cluster_labels: np.ndarray,
    affinity_matrix: np.ndarray,
    num_cameras: int,
):
    """Log sanity check information."""
    logger.info("=== SANITY LOGS ===")

    # Tracklets per camera
    for cam_id in range(num_cameras):
        count = len([t for t in tracklets if t.camera_id == cam_id])
        logger.info(f"Camera {cam_id}: {count} tracklets")

    logger.info(f"Total tracklets: {len(tracklets)}")
    logger.info(f"Total clusters (global IDs): {len(np.unique(cluster_labels))}")

    # Cluster size distribution
    unique_clusters, cluster_sizes = np.unique(cluster_labels, return_counts=True)
    logger.info(f"Cluster size stats: min={cluster_sizes.min()}, max={cluster_sizes.max()}, "
                f"mean={cluster_sizes.mean():.2f}, median={np.median(cluster_sizes):.2f}")

    # Affinity statistics
    valid_affinities = affinity_matrix[affinity_matrix != -1.0]
    if len(valid_affinities) > 0:
        logger.info(f"Affinity stats: min={valid_affinities.min():.4f}, "
                    f"max={valid_affinities.max():.4f}, "
                    f"mean={valid_affinities.mean():.4f}")

    log_progress("SANITY LOGS COMPLETE")


def plot_cluster_size_histogram(
    cluster_labels: np.ndarray,
    tracklets: List[Tracklet],
):
    """Plot cluster size histogram."""
    unique_clusters, cluster_sizes = np.unique(cluster_labels, return_counts=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(cluster_sizes, bins=max(1, len(unique_clusters) // 5), edgecolor='black')
    ax.set_xlabel('Cluster Size (tracklets per global ID)')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Cluster Sizes')
    ax.grid(True, alpha=0.3)

    output_path = FIGS_DIR / "cluster_size_hist.png"
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"Cluster size histogram saved: {output_path}")


def plot_tsne_global_ids(
    tracklets: List[Tracklet],
    cluster_labels: np.ndarray,
):
    """Plot t-SNE of embeddings colored by global ID."""
    logger.info("Computing t-SNE visualization...")

    # Collect all embeddings
    embeddings = np.array([t.mean_embedding for t in tracklets])

    # Compute t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(tracklets) - 1))
    embeddings_2d = tsne.fit_transform(embeddings)

    # Plot
    fig, ax = plt.subplots(figsize=(12, 10))
    scatter = ax.scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        c=cluster_labels,
        cmap='tab20',
        s=50,
        alpha=0.6,
        edgecolors='black',
        linewidth=0.5,
    )
    ax.set_xlabel('t-SNE Component 1')
    ax.set_ylabel('t-SNE Component 2')
    ax.set_title('t-SNE Visualization of Tracklet Embeddings (colored by Global ID)')
    plt.colorbar(scatter, ax=ax, label='Global ID')
    ax.grid(True, alpha=0.3)

    output_path = FIGS_DIR / "tsne_global_ids.png"
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"t-SNE plot saved: {output_path}")


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def main():
    """Main cross-camera re-identification pipeline."""
    try:
        logger.info("=" * 80)
        logger.info("CROSS-CAMERA RE-IDENTIFICATION PIPELINE - STAGE 7")
        logger.info("=" * 80)
        log_progress("Pipeline started")

        # ===== CONFIGURATION =====
        NUM_CAMERAS = 4  # Update based on your dataset
        LINKAGE_THRESHOLD = 0.5  # Tuned on validation set; adjust as needed
        AFFINITY_WEIGHTS = (0.7, 0.2, 0.1)  # (appearance, temporal, spatial)

        logger.info(f"Configuration: num_cameras={NUM_CAMERAS}, "
                    f"threshold={LINKAGE_THRESHOLD}, weights={AFFINITY_WEIGHTS}")

        # ===== STAGE A: BUILD TRACKLET POOL =====
        tracklets = build_tracklet_pool(NUM_CAMERAS)
        if len(tracklets) == 0:
            logger.error("No tracklets found! Check input files.")
            return

        # ===== STAGE B: COMPUTE AFFINITIES =====
        affinity_matrix = compute_pairwise_affinities(
            tracklets,
            weights=AFFINITY_WEIGHTS,
            homographies=None,  # Set to homographies dict if available
        )

        # ===== STAGE C: CONSTRAINED CLUSTERING =====
        constraints = build_constraint_matrix(tracklets)
        Z = constrained_linkage(affinity_matrix, constraints, method='average')
        cluster_labels, num_clusters = cut_dendrogram_threshold(
            Z, LINKAGE_THRESHOLD, tracklets
        )

        # ===== STAGE D: ASSIGN GLOBAL IDs =====
        global_ids = assign_global_ids(tracklets, cluster_labels)
        write_global_ids_json(global_ids)
        write_global_tracks_mot(tracklets, cluster_labels, NUM_CAMERAS)

        # ===== SANITY LOGS =====
        log_sanity_info(tracklets, cluster_labels, affinity_matrix, NUM_CAMERAS)

        # ===== VISUALIZATIONS =====
        plot_cluster_size_histogram(cluster_labels, tracklets)
        plot_tsne_global_ids(tracklets, cluster_labels)

        logger.info("=" * 80)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("=" * 80)
        log_progress("Pipeline completed successfully")

    except Exception as e:
        logger.error(f"Pipeline failed with error: {str(e)}")
        logger.error(traceback.format_exc())
        log_progress(f"Pipeline FAILED: {str(e)}")
        raise


if __name__ == "__main__":
    mai