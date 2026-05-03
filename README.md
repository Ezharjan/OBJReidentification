# Cross-Camera Object Re-Identification Pipeline

An end-to-end system that **detects, tracks, and re-identifies objects (people and vehicles) as they move across multiple camera views**, producing globally consistent IDs. Given video from N cameras, the pipeline outputs annotated footage where the same physical object keeps the same ID and color in every camera.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![CUDA](https://img.shields.io/badge/CUDA-12.x-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## How It Works

The pipeline runs in eight sequential stages:

```
00_setup          System validation, CUDA checks, model weight downloads
      |
01_download_data  3-tier dataset acquisition (MOT17 -> MOT20 -> synthetic fallback)
      |
02_prepare_data   Convert to canonical per-camera format (frames + MOT-style GT)
      |
03_run_tracking   YOLOv8x detection + BoTSORT intra-camera tracking + ReID embeddings
      |
04_cross_cam_reid Hierarchical cross-camera ID stitching via appearance/temporal affinity
      |
05_visualize      Per-camera annotated videos + synchronized multi-camera grid
      |
06_evaluate       HOTA, IDF1, MOTA, Rank-1/5, mAP metrics via TrackEval
      |
build_report      Self-contained HTML report with embedded videos and figures
```

## Key Technical Details

**Detection.** YOLOv8x with FP16 inference, filtering to COCO classes 0 (person), 2 (car), 3 (motorcycle), 5 (bus), 7 (truck). Input resolution starts at 1280px with automatic fallback to 960 and 640 on CUDA OOM.

**Tracking.** BoxMOT BoTSORT-ReID for intra-camera temporal association. Parameters: `track_high_thresh=0.5`, `track_low_thresh=0.1`, `new_track_thresh=0.6`, `track_buffer=30`, `match_thresh=0.8`. Detections and ReID embeddings are cached to disk so re-runs skip the GPU-intensive steps.

**Cross-Camera Re-ID.** A four-stage hierarchical matching algorithm:
- **Stage A** builds a global tracklet pool from all cameras, each with a median L2-normalized embedding.
- **Stage B** computes pairwise affinity as a weighted combination: `0.7 * appearance (cosine similarity) + 0.2 * temporal feasibility + 0.1 * spatial feasibility`.
- **Stage C** runs constrained hierarchical agglomerative clustering (average linkage), enforcing that tracklets from the same camera with overlapping time spans cannot share a cluster.
- **Stage D** assigns global IDs from the resulting clusters.

**Visualization.** Bounding box colors use golden-ratio hue spacing (`hue = (global_id * 0.61803) mod 1`) for maximal visual distinction. The multi-camera grid video synchronizes all camera views and draws cross-camera identity correspondences.

## Project Structure

```
OBJReidentification/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── run_all.bat                  # One-click Windows runner
├── run_all.sh                   # One-click Linux/macOS runner
└── src/
    ├── 00_setup.py              # Environment validation + model weight downloads
    ├── 01_download_data.py      # Dataset download with 3-tier fallback
    ├── 02_prepare_data.py       # Unified format conversion (MOT17/MOT20/Synthetic)
    ├── 03_run_tracking.py       # Per-camera YOLOv8x + BoTSORT + embedding extraction
    ├── 04_cross_cam_reid.py     # Cross-camera hierarchical ID stitching
    ├── 05_visualize.py          # Annotated videos + multi-camera grid
    ├── 06_evaluate.py           # TrackEval metrics + ReID metrics
    ├── build_report.py          # Self-contained HTML report generation
    └── utils/
        ├── __init__.py
        ├── io_utils.py          # File I/O, MOT format parsing, caching
        ├── reid_utils.py        # Embedding distance, clustering, affinity
        └── viz_utils.py         # Drawing, color mapping, video encoding
```

The following directories are created at runtime and excluded from version control:

```
data/                            # Downloaded datasets
weights/                         # Model weights (YOLOv8x, OSNet)
outputs/                         # Detection cache, videos, figures, eval metrics
logs/                            # Per-stage execution logs
report/                          # Final HTML report
```

## Requirements

### Hardware
- NVIDIA GPU with 8+ GB VRAM (tested on RTX 5060 Laptop, sm_120 / Blackwell)
- 40+ GB free disk space for datasets, models, and outputs

### Software
- Python 3.10+
- CUDA 12.x (12.8 recommended for RTX 50-series)
- Conda (Anaconda or Miniconda)

## Quick Start

### 1. Clone and enter the repository

```bash
git clone https://github.com/Ezharjan/OBJReidentification.git
cd OBJReidentification
```

### 2. Create the conda environment

```bash
conda create -n cg python=3.10 -y
conda activate cg
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For RTX 50-series GPUs (sm_120 / Blackwell), install PyTorch with CUDA 12.8 support:

```bash
pip install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

### 4. Run the pipeline

**Windows:**
```cmd
run_all.bat
```

**Linux / macOS:**
```bash
chmod +x run_all.sh
./run_all.sh
```

The pipeline will automatically download data, run all stages, and open the final report.

### 5. View results

Open `report/index.html` in your browser. The report includes:
- Synchronized multi-camera grid video
- Per-camera annotated tracking videos
- Metrics table (HOTA, IDF1, MOTA, MOTP, Rank-1, Rank-5, mAP)
- t-SNE of global ID embeddings
- ID timeline, confusion matrix, and cluster distribution plots

## Dataset Acquisition

The download script (`src/01_download_data.py`) uses a 3-tier fallback strategy:

1. **MOT17** from RWTH Aachen mirror (`omnomnom.vision.rwth-aachen.de`) and motchallenge.net. Sequences MOT17-02, MOT17-04, MOT17-05, MOT17-09 are treated as four separate cameras.
2. **MOT20** from the same mirrors. Sequences MOT20-01, MOT20-02, MOT20-03 are used as three cameras.
3. **Synthetic** (offline fallback). Generates 4 cameras x 300 frames at 640x480 with synthetic bounding boxes and cross-camera shared IDs. Clearly labeled as synthetic in all outputs.

The pipeline auto-adapts to whichever dataset was successfully acquired via `data/DATASET_USED.txt`.

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **HOTA** | Higher-Order Tracking Accuracy. Jointly evaluates detection, association, and localization. |
| **IDF1** | Identity F1-score. Measures how consistently IDs are preserved over time. |
| **MOTA** | Multi-Object Tracking Accuracy. Combines false positives, false negatives, and ID switches. |
| **MOTP** | Multi-Object Tracking Precision. Average localization error of matched detections. |
| **Rank-1 / Rank-5** | Cross-camera retrieval accuracy at rank 1 and rank 5. |
| **mAP** | Mean Average Precision on cross-camera tracklet retrieval. |
| **Cross-cam accuracy** | Percentage of GT cross-camera transitions where the global ID was preserved. |

## Troubleshooting

**CUDA out of memory**: The pipeline automatically reduces `imgsz` (1280 -> 960 -> 640) and falls back to FP32 if needed. You can also close other GPU applications and check with `nvidia-smi`.

**sm_120 not supported**: Install PyTorch nightly with CUDA 12.8 wheels (see installation above). Stable PyTorch releases before late 2025 may not support Blackwell GPUs.

**Download timeouts**: The script uses 120-second connect and 300-second read timeouts with up to 3 retries per mirror. If all mirrors fail, the synthetic fallback runs locally with no network required.

**boxmot API changes**: The tracking script includes fallback paths for both boxmot v16 (`create_tracker`) and v17+ (direct `BoTSORT` class import).

## Error Handling

Every stage wraps external calls in retry logic with exponential backoff (up to 3 attempts). CUDA OOM triggers automatic batch size and resolution reduction. All errors are logged to `logs/<stage>.log` with full tracebacks. The pipeline writes progress to `PROGRESS.log` after each stage.

## Citation

If you use this software in your research, please cite:

```bibtex
@software{ezharjan2026crosscamera,
  author    = {Aiersilan, Aizierjiang},
  title     = {Cross-Camera Object Re-Identification Pipeline},
  year      = {2026},
  url       = {https://github.com/Ezharjan/OBJReidentification},
  license   = {MIT}
}
```

## Author

**Aizierjiang Aiersilan**

## License

MIT License. See [LICENSE](LICENSE) for details.
