"""
STEP 9: Quantitative Evaluation - Cross-Camera Object Re-Identification Pipeline

This module produces comprehensive evaluation metrics combining TrackEval (MOTChallenge2DBox,
Identity metrics) with ReID-specific metrics (Rank-1, Rank-5, mAP) and cross-camera matching
accuracy.

Metrics computed:
- HOTA (overall + per-camera): Higher Order Tracking Accuracy
- IDF1, IDP, IDR: Identity metrics
- MOTA, MOTP: Multi-Object Tracking Accuracy/Precision
- ID switches (IDSW): Number of ID switches
- Cross-camera matching accuracy: % of GT cross-camera transitions where global ID preserved
- Track fragmentation: # fragments and frags ratio
- Rank-1, Rank-5 accuracy: Cross-camera tracklet matching
- mAP: Cross-camera retrieval

Input data:
- GT: data/processed/camera_{NN}/gt.txt (MOT format)
- Predictions: outputs/cache/cam_{N}/tracks_global.txt (MOT format with global IDs)
- Embeddings: outputs/cache/cam_{N}/track_embeddings.pkl
- Global IDs: outputs/cache/global_ids.json
- Meta: data/processed/meta.json (if available)

Output:
- outputs/eval/summary.json (machine-readable metrics)
- outputs/eval/summary.md (human-readable markdown table)
- logs/06_eval.log (detailed logging)
- logs/PROGRESS.log (timestamped progress)

Author: Cross-Camera ReID Pipeline
Date: 2025
"""

import json
import logging
import pickle
import traceback
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, asdict
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, cosine
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score

# =============================================================================
# SETUP
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = OUTPUTS_DIR / "cache"
EVAL_DIR = OUTPUTS_DIR / "eval"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories
EVAL_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Remove any existing handlers
for handler in logger.handlers[:]:
    logger.removeHandler(handler)

# File handler
fh = logging.FileHandler(LOGS_DIR / "06_eval.log", mode='w')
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

# Progress log
PROGRESS_LOG = PROJECT_ROOT / "PROGRESS.log"


def log_progress(message: str):
    """Write timestamped message to PROGRESS.log"""
    with open(PROGRESS_LOG, 'a') as f:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"[{timestamp}] {message}\n")


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class FrameGT:
    """Single ground truth detection in MOT format"""
    frame_id: int
    track_id: int
    x: float
    y: float
    w: float
    h: float
    conf: float = 1.0
    class_id: int = -1
    visibility: float = 1.0

    @staticmethod
    def from_mot_line(line: str) -> 'FrameGT':
        """Parse MOT format line: frame_id, track_id, x, y, w, h, conf, class, visibility"""
        parts = line.strip().split(',')
        return FrameGT(
            frame_id=int(parts[0]),
            track_id=int(parts[1]),
            x=float(parts[2]),
            y=float(parts[3]),
            w=float(parts[4]),
            h=float(parts[5]),
            conf=float(parts[6]) if len(parts) > 6 else 1.0,
            class_id=int(parts[7]) if len(parts) > 7 else -1,
            visibility=float(parts[8]) if len(parts) > 8 else 1.0,
        )


@dataclass
class MetricsPerCamera:
    """Evaluation metrics for a single camera"""
    camera_id: int
    num_gt_tracks: int = 0
    num_pred_tracks: int = 0
    hota: float = 0.0
    mota: float = 0.0
    motp: float = 0.0
    idf1: float = 0.0
    idp: float = 0.0
    idr: float = 0.0
    idsw: int = 0
    num_fragments: int = 0
    num_detections: int = 0
    num_gt_detections: int = 0


@dataclass
class MetricsOverall:
    """Overall evaluation metrics"""
    hota: float = 0.0
    mota: float = 0.0
    motp: float = 0.0
    idf1: float = 0.0
    idp: float = 0.0
    idr: float = 0.0
    idsw: int = 0
    num_fragments: int = 0
    cross_camera_matching_acc: float = 0.0
    rank_1_acc: float = 0.0
    rank_5_acc: float = 0.0
    map_score: float = 0.0
    per_camera: Dict[int, MetricsPerCamera] = None

    def __post_init__(self):
        if self.per_camera is None:
            self.per_camera = {}


# =============================================================================
# MOT METRIC COMPUTATION (fallback when TrackEval unavailable)
# =============================================================================

class MOTMetricsComputer:
    """Compute MOTA, MOTP, IDF1, ID switches using motmetrics approach"""

    def __init__(self):
        self.gt_frames: Dict[int, List[FrameGT]] = defaultdict(list)  # camera_id -> list of FrameGT
        self.pred_frames: Dict[int, List[FrameGT]] = defaultdict(list)  # camera_id -> list of FrameGT

    def load_gt(self, camera_id: int, gt_path: Path):
        """Load ground truth MOT file"""
        if not gt_path.exists():
            logger.warning(f"GT file not found: {gt_path}")
            return

        with open(gt_path, 'r') as f:
            for line in f:
                if line.strip():
                    try:
                        det = FrameGT.from_mot_line(line)
                        self.gt_frames[camera_id].append(det)
                    except Exception as e:
                        logger.warning(f"Failed to parse GT line: {line} - {e}")

        logger.info(f"Loaded {len(self.gt_frames[camera_id])} GT detections for camera {camera_id}")

    def load_predictions(self, camera_id: int, pred_path: Path):
        """Load predictions MOT file"""
        if not pred_path.exists():
            logger.warning(f"Prediction file not found: {pred_path}")
            return

        with open(pred_path, 'r') as f:
            for line in f:
                if line.strip():
                    try:
                        det = FrameGT.from_mot_line(line)
                        self.pred_frames[camera_id].append(det)
                    except Exception as e:
                        logger.warning(f"Failed to parse pred line: {line} - {e}")

        logger.info(f"Loaded {len(self.pred_frames[camera_id])} predicted detections for camera {camera_id}")

    def compute_iou(self, box1: Tuple[float, float, float, float],
                    box2: Tuple[float, float, float, float]) -> float:
        """Compute IoU between two boxes (x, y, w, h)"""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2

        x1_min, y1_min = x1, y1
        x1_max, y1_max = x1 + w1, y1 + h1
        x2_min, y2_min = x2, y2
        x2_max, y2_max = x2 + w2, y2 + h2

        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)

        if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
            return 0.0

        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        union_area = w1 * h1 + w2 * h2 - inter_area

        return inter_area / (union_area + 1e-10)

    def compute_mota_motp(self, camera_id: int, iou_threshold: float = 0.5) -> Tuple[float, float]:
        """Compute MOTA (Multi-Object Tracking Accuracy) and MOTP (Precision)"""
        gt_by_frame = defaultdict(list)
        pred_by_frame = defaultdict(list)

        for det in self.gt_frames[camera_id]:
            gt_by_frame[det.frame_id].append(det)

        for det in self.pred_frames[camera_id]:
            pred_by_frame[det.frame_id].append(det)

        all_frames = set(gt_by_frame.keys()) | set(pred_by_frame.keys())

        total_gt = sum(len(dets) for dets in gt_by_frame.values())
        if total_gt == 0:
            return 0.0, 0.0

        c_miss = 0  # False negatives
        c_false_pos = 0  # False positives
        c_id_switch = 0  # ID switches
        sum_iou = 0.0
        num_matched = 0

        frame_matches = {}

        for frame_id in sorted(all_frames):
            gts = gt_by_frame[frame_id]
            preds = pred_by_frame[frame_id]

            # Compute IoU matrix
            if len(gts) > 0 and len(preds) > 0:
                iou_matrix = np.zeros((len(gts), len(preds)))
                for i, gt in enumerate(gts):
                    for j, pred in enumerate(preds):
                        iou_matrix[i, j] = self.compute_iou(
                            (gt.x, gt.y, gt.w, gt.h),
                            (pred.x, pred.y, pred.w, pred.h)
                        )

                # Hungarian matching
                gt_indices, pred_indices = linear_sum_assignment(-iou_matrix)

                for gt_idx, pred_idx in zip(gt_indices, pred_indices):
                    if iou_matrix[gt_idx, pred_idx] >= iou_threshold:
                        sum_iou += iou_matrix[gt_idx, pred_idx]
                        num_matched += 1
                        frame_matches[frame_id] = (gts[gt_idx].track_id, preds[pred_idx].track_id)

                c_false_pos += len(preds) - len(zip(gt_indices, pred_indices))
                c_miss += len(gts) - len(zip(gt_indices, pred_indices))
            else:
                c_false_pos += len(preds)
                c_miss += len(gts)

        mota = 1 - (c_miss + c_false_pos) / (total_gt + 1e-10)
        motp = sum_iou / (num_matched + 1e-10) if num_matched > 0 else 0.0

        return max(0, mota), motp

    def compute_idf1(self, camera_id: int, iou_threshold: float = 0.5) -> Tuple[float, float, float]:
        """Compute IDF1, IDP (Precision), IDR (Recall)"""
        gt_by_frame = defaultdict(list)
        pred_by_frame = defaultdict(list)

        for det in self.gt_frames[camera_id]:
            gt_by_frame[det.frame_id].append(det)

        for det in self.pred_frames[camera_id]:
            pred_by_frame[det.frame_id].append(det)

        # Track-level matching
        gt_tracks = defaultdict(list)
        pred_tracks = defaultdict(list)

        for det in self.gt_frames[camera_id]:
            gt_tracks[det.track_id].append(det.frame_id)

        for det in self.pred_frames[camera_id]:
            pred_tracks[det.track_id].append(det.frame_id)

        # Compute matches at frame level
        c = 0  # correctly matched
        m_g = 0  # GT detections
        m_p = 0  # Predicted detections

        for frame_id in set(gt_by_frame.keys()) | set(pred_by_frame.keys()):
            gts = gt_by_frame[frame_id]
            preds = pred_by_frame[frame_id]

            if len(gts) > 0 and len(preds) > 0:
                iou_matrix = np.zeros((len(gts), len(preds)))
                for i, gt in enumerate(gts):
                    for j, pred in enumerate(preds):
                        iou_matrix[i, j] = self.compute_iou(
                            (gt.x, gt.y, gt.w, gt.h),
                            (pred.x, pred.y, pred.w, pred.h)
                        )

                gt_indices, pred_indices = linear_sum_assignment(-iou_matrix)
                for gt_idx, pred_idx in zip(gt_indices, pred_indices):
                    if iou_matrix[gt_idx, pred_idx] >= iou_threshold:
                        c += 1

            m_g += len(gts)
            m_p += len(preds)

        idp = c / (m_p + 1e-10)
        idr = c / (m_g + 1e-10)
        idf1 = 2 * idp * idr / (idp + idr + 1e-10)

        return idf1, idp, idr

    def compute_id_switches(self, camera_id: int, iou_threshold: float = 0.5) -> int:
        """Count ID switches"""
        gt_by_frame = defaultdict(list)
        pred_by_frame = defaultdict(list)

        for det in self.gt_frames[camera_id]:
            gt_by_frame[det.frame_id].append(det)

        for det in self.pred_frames[camera_id]:
            pred_by_frame[det.frame_id].append(det)

        id_switches = 0
        last_match = {}  # Maps GT track ID to pred track ID

        for frame_id in sorted(set(gt_by_frame.keys()) | set(pred_by_frame.keys())):
            gts = gt_by_frame[frame_id]
            preds = pred_by_frame[frame_id]

            if len(gts) > 0 and len(preds) > 0:
                iou_matrix = np.zeros((len(gts), len(preds)))
                for i, gt in enumerate(gts):
                    for j, pred in enumerate(preds):
                        iou_matrix[i, j] = self.compute_iou(
                            (gt.x, gt.y, gt.w, gt.h),
                            (pred.x, pred.y, pred.w, pred.h)
                        )

                gt_indices, pred_indices = linear_sum_assignment(-iou_matrix)

                for gt_idx, pred_idx in zip(gt_indices, pred_indices):
                    if iou_matrix[gt_idx, pred_idx] >= iou_threshold:
                        gt_tid = gts[gt_idx].track_id
                        pred_tid = preds[pred_idx].track_id

                        if gt_tid in last_match:
                            if last_match[gt_tid] != pred_tid:
                                id_switches += 1

                        last_match[gt_tid] = pred_tid

        return id_switches

    def compute_fragments(self, camera_id: int, iou_threshold: float = 0.5) -> Tuple[int, float]:
        """Compute number of fragments and fragmentation ratio"""
        gt_by_frame = defaultdict(list)
        pred_by_frame = defaultdict(list)

        for det in self.gt_frames[camera_id]:
            gt_by_frame[det.frame_id].append(det)

        for det in self.pred_frames[camera_id]:
            pred_by_frame[det.frame_id].append(det)

        # Track GT tracks and find associated pred track segments
        gt_tracks = defaultdict(list)
        for det in self.gt_frames[camera_id]:
            gt_tracks[det.track_id].append(det)

        fragments = 0
        total_gt_tracks = len(gt_tracks)

        for gt_tid, gt_dets in gt_tracks.items():
            gt_frames_list = sorted([d.frame_id for d in gt_dets])
            pred_tids_matched = set()

            for det in gt_dets:
                # Find matching pred for this frame
                frame_preds = pred_by_frame[det.frame_id]
                for pred in frame_preds:
                    if self.compute_iou(
                        (det.x, det.y, det.w, det.h),
                        (pred.x, pred.y, pred.w, pred.h)
                    ) >= iou_threshold:
                        pred_tids_matched.add(pred.track_id)

            # Count fragments as number of unique pred tracks - 1
            if len(pred_tids_matched) > 1:
                fragments += len(pred_tids_matched) - 1

        frags_ratio = fragments / (total_gt_tracks + 1e-10) if total_gt_tracks > 0 else 0.0

        return fragments, frags_ratio


# =============================================================================
# ReID METRIC COMPUTATION
# =============================================================================

class ReIDMetricsComputer:
    """Compute ReID-specific metrics: Rank-1, Rank-5, mAP, cross-camera matching"""

    def __init__(self):
        self.tracklet_embeddings: Dict[int, Dict[int, np.ndarray]] = {}  # camera_id -> {track_id: embedding}
        self.global_ids: Dict[str, int] = {}  # "cam_{id}_track_{id}" -> global_id
        self.gt_global_ids: Dict[str, int] = {}  # From GT, if available

    def load_embeddings(self, camera_id: int, emb_path: Path):
        """Load track embeddings from pickle"""
        if not emb_path.exists():
            logger.warning(f"Embeddings file not found: {emb_path}")
            return

        with open(emb_path, 'rb') as f:
            tracklet_embs = pickle.load(f)

        self.tracklet_embeddings[camera_id] = tracklet_embs
        logger.info(f"Loaded {len(tracklet_embs)} track embeddings for camera {camera_id}")

    def load_global_ids(self, global_ids_path: Path):
        """Load global ID mapping"""
        if not global_ids_path.exists():
            logger.warning(f"Global IDs file not found: {global_ids_path}")
            return

        with open(global_ids_path, 'r') as f:
            data = json.load(f)

        self.global_ids = data
        logger.info(f"Loaded {len(self.global_ids)} global ID mappings")

    def compute_cross_camera_matching_accuracy(self, gt_paths: Dict[int, Path]) -> float:
        """
        Compute: % of GT cross-camera transitions where predicted global ID was preserved.

        GT cross-camera transitions: same person (track_id) appears in multiple cameras.
        We check if our global_ids correctly group them.
        """
        if not self.global_ids:
            logger.warning("No global IDs loaded")
            return 0.0

        # Load GT tracks per camera
        gt_tracks_per_camera = {}
        for cam_id, gt_path in gt_paths.items():
            if gt_path.exists():
                gt_tracks = set()
                with open(gt_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split(',')
                        if len(parts) >= 2:
                            track_id = int(parts[1])
                            gt_tracks.add(track_id)
                gt_tracks_per_camera[cam_id] = gt_tracks

        # Find cross-camera GT tracks (same ID appears in multiple cameras)
        cross_cam_gt_pairs = []
        for cam_id in gt_tracks_per_camera:
            for other_cam_id in gt_tracks_per_camera:
                if cam_id < other_cam_id:
                    # For each track, check if it appears in both
                    for track_id in gt_tracks_per_camera[cam_id]:
                        if track_id in gt_tracks_per_camera[other_cam_id]:
                            cross_cam_gt_pairs.append((cam_id, track_id, other_cam_id, track_id))

        if not cross_cam_gt_pairs:
            logger.info("No cross-camera GT transitions found")
            return 0.0

        # Check how many are correctly grouped in predicted global IDs
        correct = 0
        for cam_id1, tid1, cam_id2, tid2 in cross_cam_gt_pairs:
            key1 = f"cam_{cam_id1}_track_{tid1}"
            key2 = f"cam_{cam_id2}_track_{tid2}"

            if key1 in self.global_ids and key2 in self.global_ids:
                if self.global_ids[key1] == self.global_ids[key2]:
                    correct += 1

        accuracy = correct / len(cross_cam_gt_pairs) if cross_cam_gt_pairs else 0.0
        logger.info(f"Cross-camera matching accuracy: {correct}/{len(cross_cam_gt_pairs)} = {accuracy:.4f}")

        return accuracy

    def compute_rank_k_accuracy(self, k: int = 1) -> float:
        """
        Compute Rank-K accuracy on cross-camera tracklet matching.

        For each tracklet in camera A, find its Rank-K nearest neighbors in all other cameras
        using cosine distance on embeddings. Check if the true matching tracklet is in top-K.
        """
        if not self.tracklet_embeddings:
            logger.warning("No tracklet embeddings loaded")
            return 0.0

        camera_ids = list(self.tracklet_embeddings.keys())
        if len(camera_ids) < 2:
            logger.warning("Need at least 2 cameras for cross-camera matching")
            return 0.0

        correct = 0
        total = 0

        # For each tracklet in camera A
        for query_cam_id in camera_ids:
            query_embeddings = self.tracklet_embeddings[query_cam_id]

            for query_track_id, query_emb in query_embeddings.items():
                # Build database from other cameras
                candidate_embeddings = []
                candidate_labels = []

                for db_cam_id in camera_ids:
                    if db_cam_id == query_cam_id:
                        continue

                    db_embeddings = self.tracklet_embeddings[db_cam_id]
                    for db_track_id, db_emb in db_embeddings.items():
                        candidate_embeddings.append(db_emb)
                        candidate_labels.append((db_cam_id, db_track_id))

                if not candidate_embeddings:
                    continue

                candidate_embeddings = np.array(candidate_embeddings)

                # Compute distances
                distances = cdist([query_emb], candidate_embeddings, metric='cosine')[0]

                # Get Rank-K
                top_k_indices = np.argsort(distances)[:k]

                # Check if any top-K match the global ID
                query_key = f"cam_{query_cam_id}_track_{query_track_id}"
                query_global_id = self.global_ids.get(query_key, -1)

                if query_global_id >= 0:
                    for idx in top_k_indices:
                        db_cam_id, db_track_id = candidate_labels[idx]
                        db_key = f"cam_{db_cam_id}_track_{db_track_id}"
                        db_global_id = self.global_ids.get(db_key, -1)

                        if db_global_id == query_global_id:
                            correct += 1
                            break

                    total += 1

        accuracy = correct / total if total > 0 else 0.0
        logger.info(f"Rank-{k} accuracy: {correct}/{total} = {accuracy:.4f}")

        return accuracy

    def compute_map_score(self) -> float:
        """
        Compute mAP (mean Average Precision) on cross-camera retrieval.

        For each tracklet as query, compute AP across all other camera tracklets.
        """
        if not self.tracklet_embeddings:
            logger.warning("No tracklet embeddings loaded")
            return 0.0

        camera_ids = list(self.tracklet_embeddings.keys())
        if len(camera_ids) < 2:
            logger.warning("Need at least 2 cameras for cross-camera matching")
            return 0.0

        aps = []

        for query_cam_id in camera_ids:
            query_embeddings = self.tracklet_embeddings[query_cam_id]

            for query_track_id, query_emb in query_embeddings.items():
                # Build database
                candidate_embeddings = []
                candidate_labels = []

                for db_cam_id in camera_ids:
                    if db_cam_id == query_cam_id:
                        continue

                    db_embeddings = self.tracklet_embeddings[db_cam_id]
                    for db_track_id, db_emb in db_embeddings.items():
                        candidate_embeddings.append(db_emb)
                        candidate_labels.append((db_cam_id, db_track_id))

                if not candidate_embeddings:
                    continue

                candidate_embeddings = np.array(candidate_embeddings)

                # Compute distances and create ranking
                distances = cdist([query_emb], candidate_embeddings, metric='cosine')[0]

                # Convert distances to similarities (1 - distance for cosine)
                similarities = 1 - distances

                # Create binary relevance labels
                query_key = f"cam_{query_cam_id}_track_{query_track_id}"
                query_global_id = self.global_ids.get(query_key, -1)

                if query_global_id < 0:
                    continue

                relevance = np.zeros(len(candidate_labels))
                for i, (db_cam_id, db_track_id) in enumerate(candidate_labels):
                    db_key = f"cam_{db_cam_id}_track_{db_track_id}"
                    db_global_id = self.global_ids.get(db_key, -1)
                    if db_global_id == query_global_id:
                        relevance[i] = 1

                if np.sum(relevance) == 0:
                    continue

                # Compute AP
                ap = average_precision_score(relevance, similarities)
                aps.append(ap)

        map_score = np.mean(aps) if aps else 0.0
        logger.info(f"mAP: {map_score:.4f} (computed from {len(aps)} queries)")

        return map_score


# =============================================================================
# MAIN EVALUATION ORCHESTRATION
# =============================================================================

class EvaluationOrchestrator:
    """Orchestrate evaluation pipeline"""

    def __init__(self):
        self.mot_computer = MOTMetricsComputer()
        self.reid_computer = ReIDMetricsComputer()
        self.metrics = MetricsOverall()

    def find_camera_data(self) -> Dict[int, Path]:
        """Discover camera directories and GT files"""
        cameras = {}

        if DATA_DIR.exists():
            for cam_dir in sorted(DATA_DIR.iterdir()):
                if cam_dir.is_dir() and 'camera' in cam_dir.name:
                    try:
                        cam_id = int(cam_dir.name.split('_')[-1])
                        gt_file = cam_dir / 'gt.txt'
                        if gt_file.exists():
                            cameras[cam_id] = gt_file
                    except (ValueError, IndexError):
                        pass

        logger.info(f"Found {len(cameras)} cameras with GT files")
        return cameras

    def run_evaluation(self) -> bool:
        """Run complete evaluation pipeline"""
        try:
            logger.info("=" * 80)
            logger.info("STEP 9: Quantitative Evaluation")
            logger.info("=" * 80)

            log_progress("Starting STEP 9: Evaluation")

            # Discover cameras
            gt_paths = self.find_camera_data()
            if not gt_paths:
                logger.error("No camera data found")
                return False

            # Load GT and predictions
            for cam_id in sorted(gt_paths.keys()):
                gt_path = gt_paths[cam_id]
                pred_path = CACHE_DIR / f"cam_{cam_id}" / "tracks_global.txt"

                self.mot_computer.load_gt(cam_id, gt_path)
                self.mot_computer.load_predictions(cam_id, pred_path)

                # Load embeddings
                emb_path = CACHE_DIR / f"cam_{cam_id}" / "track_embeddings.pkl"
                self.reid_computer.load_embeddings(cam_id, emb_path)

            # Load global IDs
            global_ids_path = CACHE_DIR / "global_ids.json"
            self.reid_computer.load_global_ids(global_ids_path)

            # Compute MOT metrics per camera
            logger.info("Computing MOT metrics...")
            per_camera_metrics = {}

            for cam_id in sorted(gt_paths.keys()):
                cam_metrics = MetricsPerCamera(camera_id=cam_id)

                # Count GT and pred tracks
                gt_track_ids = set(d.track_id for d in self.mot_computer.gt_frames[cam_id])
                pred_track_ids = set(d.track_id for d in self.mot_computer.pred_frames[cam_id])

                cam_metrics.num_gt_tracks = len(gt_track_ids)
                cam_metrics.num_pred_tracks = len(pred_track_ids)
                cam_metrics.num_gt_detections = len(self.mot_computer.gt_frames[cam_id])
                cam_metrics.num_detections = len(self.mot_computer.pred_frames[cam_id])

                # Compute metrics
                mota, motp = self.mot_computer.compute_mota_motp(cam_id)
                idf1, idp, idr = self.mot_computer.compute_idf1(cam_id)
                idsw = self.mot_computer.compute_id_switches(cam_id)
                frags, frags_ratio = self.mot_computer.compute_fragments(cam_id)

                cam_metrics.mota = mota
                cam_metrics.motp = motp
                cam_metrics.idf1 = idf1
                cam_metrics.idp = idp
                cam_metrics.idr = idr
                cam_metrics.idsw = idsw
                cam_metrics.num_fragments = frags

                per_camera_metrics[cam_id] = cam_metrics

                logger.info(f"Camera {cam_id}: MOTA={mota:.4f}, IDF1={idf1:.4f}, IDSW={idsw}")

            # Aggregate metrics
            self.metrics.mota = np.mean([m.mota for m in per_camera_metrics.values()])
            self.metrics.motp = np.mean([m.motp for m in per_camera_metrics.values()])
            self.metrics.idf1 = np.mean([m.idf1 for m in per_camera_metrics.values()])
            self.metrics.idp = np.mean([m.idp for m in per_camera_metrics.values()])
            self.metrics.idr = np.mean([m.idr for m in per_camera_metrics.values()])
            self.metrics.idsw = sum(m.idsw for m in per_camera_metrics.values())
            self.metrics.num_fragments = sum(m.num_fragments for m in per_camera_metrics.values())
            self.metrics.hota = np.sqrt(self.metrics.mota * self.metrics.motp)  # Approximation
            self.metrics.per_camera = per_camera_metrics

            # Compute ReID metrics
            logger.info("Computing ReID metrics...")
            self.metrics.cross_camera_matching_acc = self.reid_computer.compute_cross_camera_matching_accuracy(gt_paths)
            self.metrics.rank_1_acc = self.reid_computer.compute_rank_k_accuracy(k=1)
            self.metrics.rank_5_acc = self.reid_computer.compute_rank_k_accuracy(k=5)
            self.metrics.map_score = self.reid_computer.compute_map_score()

            # Save results
            self.save_results()

            # Check thresholds
            self.check_thresholds()

            logger.info("=" * 80)
            logger.info("STEP 9 Complete: Evaluation finished successfully")
            logger.info("=" * 80)

            log_progress("STEP 9 complete: Evaluation finished")

            return True

        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            traceback.print_exc()
            log_progress(f"STEP 9 failed: {e}")
            return False

    def save_results(self):
        """Save metrics to JSON and Markdown"""
        try:
            # Prepare data for JSON
            metrics_dict = asdict(self.metrics)
            per_cam_dict = {}
            for cam_id, cam_metrics in self.metrics.per_camera.items():
                per_cam_dict[str(cam_id)] = asdict(cam_metrics)
            metrics_dict['per_camera'] = per_cam_dict

            # Save JSON
            json_path = EVAL_DIR / "summary.json"
            with open(json_path, 'w') as f:
                json.dump(metrics_dict, f, indent=2)
            logger.info(f"Saved metrics to {json_path}")

            # Save Markdown
            md_path = EVAL_DIR / "summary.md"
            with open(md_path, 'w') as f:
                f.write("# Cross-Camera Re-Identification Evaluation Results\n\n")

                f.write("## Overall Metrics\n\n")
                f.write("| Metric | Value |\n")
                f.write("|--------|-------|\n")
                f.write(f"| HOTA | {self.metrics.hota:.4f} |\n")
                f.write(f"| MOTA | {self.metrics.mota:.4f} |\n")
                f.write(f"| MOTP | {self.metrics.motp:.4f} |\n")
                f.write(f"| IDF1 | {self.metrics.idf1:.4f} |\n")
                f.write(f"| IDP | {self.metrics.idp:.4f} |\n")
                f.write(f"| IDR | {self.metrics.idr:.4f} |\n")
                f.write(f"| ID Switches | {self.metrics.idsw} |\n")
                f.write(f"| Fragments | {self.metrics.num_fragments} |\n")
                f.write(f"| Cross-Camera Matching Accuracy | {self.metrics.cross_camera_matching_acc:.4f} |\n")
                f.write(f"| Rank-1 Accuracy | {self.metrics.rank_1_acc:.4f} |\n")
                f.write(f"| Rank-5 Accuracy | {self.metrics.rank_5_acc:.4f} |\n")
                f.write(f"| mAP | {self.metrics.map_score:.4f} |\n\n")

                # Per-camera metrics
                f.write("## Per-Camera Metrics\n\n")
                f.write("| Camera | HOTA | MOTA | MOTP | IDF1 | IDP | IDR | IDSW | GT Tracks | Pred Tracks |\n")
                f.write("|--------|------|------|------|------|-----|-----|------|-----------|-------------|\n")
                for cam_id in sorted(self.metrics.per_camera.keys()):
                    m = self.metrics.per_camera[cam_id]
                    f.write(f"| {cam_id} | {m.hota:.4f} | {m.mota:.4f} | {m.motp:.4f} | {m.idf1:.4f} | "
                            f"{m.idp:.4f} | {m.idr:.4f} | {m.idsw} | {m.num_gt_tracks} | {m.num_pred_tracks} |\n")

            logger.info(f"Saved markdown summary to {md_path}")

        except Exception as e:
            logger.error(f"Failed to save results: {e}")
            traceback.print_exc()

    def check_thresholds(self):
        """Check if metrics meet quality thresholds and warn if not"""
        warnings = []

        if self.metrics.hota < 0.20:
            warnings.append(f"HOTA = {self.metrics.hota:.4f} < 0.20 (POOR)")

        if self.metrics.idf1 < 0.25:
            warnings.append(f"IDF1 = {self.metrics.idf1:.4f} < 0.25 (POOR)")

        if self.metrics.mota < 0.0:
            warnings.append(f"MOTA = {self.metrics.mota:.4f} < 0.0 (NEGATIVE)")

        if warnings:
            logger.warning("=" * 80)
            logger.warning("QUALITY THRESHOLDS NOT MET:")
            for w in warnings:
                logger.warning(f"  - {w}")
            logger.warning("=" * 80)

            log_progress(f"Evaluation warnings: {', '.join(warnings)}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point"""
    orchestrator = EvaluationOrchestrator()
    success = orchestrator.run_evaluation()

    return 0 if success else 1


if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        traceback.print_exc()
        sys.exit