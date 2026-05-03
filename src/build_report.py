#!/usr/bin/env python3
"""
Generate a comprehensive HTML report for cross-camera re-identification pipeline.

Reads metadata, summary statistics, and visualizations to create a self-contained
interactive report with embedded videos, metrics, and pipeline diagram.
"""

import json
import base64
import traceback
from pathlib import Path
from datetime import datetime
import logging

# Setup logging
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "07_report.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)
PROGRESS_LOG = PROJECT_ROOT / "PROGRESS.log"

def log_progress(message: str):
    """Write timestamped message to PROGRESS.log"""
    with open(PROGRESS_LOG, 'a') as f:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"[{timestamp}] {message}\n")

def encode_image_base64(image_path):
    """Encode PNG image to base64 for embedding in HTML."""
    try:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except FileNotFoundError:
        logger.warning(f"Image not found: {image_path}")
        return None

def load_json(json_path):
    """Safely load JSON file."""
    try:
        with open(json_path, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        logger.warning(f"JSON file not found: {json_path}")
        return {}
    except json.JSONDecodeError:
        logger.warning(f"Invalid JSON: {json_path}")
        return {}

def get_summary_text(meta_data, summary_data):
    """Extract summary from metadata and summary JSON."""
    if isinstance(meta_data, dict):
        num_cameras = len([k for k in meta_data.keys() if k.startswith("camera")])
        if num_cameras == 0:
            num_cameras = len(meta_data)
    else:
        num_cameras = "N/A"

    dataset_file = PROJECT_ROOT / "data" / "DATASET_USED.txt"
    try:
        dataset = dataset_file.read_text().splitlines()[0].strip()
    except Exception:
        dataset = "Unknown Dataset"

    hota = summary_data.get("hota", summary_data.get("metrics", {}).get("hota", 0))
    idf1 = summary_data.get("idf1", summary_data.get("metrics", {}).get("idf1", 0))

    try:
        hota_str = f"{float(hota):.3f}"
    except (ValueError, TypeError):
        hota_str = str(hota)
    try:
        idf1_str = f"{float(idf1):.3f}"
    except (ValueError, TypeError):
        idf1_str = str(idf1)

    return (
        f"This report presents results from a cross-camera object re-identification pipeline "
        f"using the {dataset} dataset. The pipeline processed {num_cameras} camera streams. "
        f"Headline metrics: HOTA={hota_str}, IDF1={idf1_str}. "
        f"The pipeline performs detection, local tracking, embedding extraction, "
        f"cross-camera clustering, and global identity assignment."
    )

def build_metrics_table_html(summary_data):
    """Generate HTML table from summary metrics."""
    metrics = summary_data.get("metrics", {})

    if not metrics:
        return "<p>No metrics available.</p>"

    html = '<table class="metrics-table">\n<thead><tr><th>Metric</th><th>Value</th></tr></thead>\n<tbody>\n'

    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            formatted_value = f"{value:.4f}" if isinstance(value, float) else str(value)
        else:
            formatted_value = str(value)

        html += f"<tr><td>{key.upper()}</td><td>{formatted_value}</td></tr>\n"

    html += "</tbody>\n</table>\n"
    return html

def build_pipeline_diagram_svg():
    """Generate SVG diagram of the pipeline architecture."""
    return """
    <svg class="pipeline-diagram" viewBox="0 0 1000 200" xmlns="http://www.w3.org/2000/svg">
        <defs>
            <style>
                .pipeline-box { fill: #2a5ccc; stroke: #fff; stroke-width: 2; }
                .pipeline-text { fill: #fff; font-size: 14px; font-weight: bold; text-anchor: middle; }
                .pipeline-arrow { stroke: #ccc; stroke-width: 2; fill: none; marker-end: url(#arrowhead); }
            </style>
            <marker id="arrowhead" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
                <polygon points="0 0, 10 3, 0 6" fill="#ccc" />
            </marker>
        </defs>

        <!-- Boxes -->
        <rect class="pipeline-box" x="10" y="60" width="100" height="80" rx="5" />
        <text class="pipeline-text" x="60" y="110">Detection</text>

        <rect class="pipeline-box" x="140" y="60" width="100" height="80" rx="5" />
        <text class="pipeline-text" x="190" y="110">Local Track</text>

        <rect class="pipeline-box" x="270" y="60" width="100" height="80" rx="5" />
        <text class="pipeline-text" x="320" y="110">Embeddings</text>

        <rect class="pipeline-box" x="400" y="60" width="120" height="80" rx="5" />
        <text class="pipeline-text" x="460" y="110">Cross-Camera</text>
        <text class="pipeline-text" x="460" y="128">Clustering</text>

        <rect class="pipeline-box" x="560" y="60" width="100" height="80" rx="5" />
        <text class="pipeline-text" x="610" y="110">Global IDs</text>

        <!-- Arrows -->
        <line class="pipeline-arrow" x1="110" y1="100" x2="140" y2="100" />
        <line class="pipeline-arrow" x1="240" y1="100" x2="270" y2="100" />
        <line class="pipeline-arrow" x1="370" y1="100" x2="400" y2="100" />
        <line class="pipeline-arrow" x1="520" y1="100" x2="560" y2="100" />
    </svg>
    """

def build_video_grid_html(outputs_dir):
    """Generate HTML for video grid with fallback."""
    videos_dir = outputs_dir / "videos"
    html = ""

    if not videos_dir.exists():
        logger.warning(f"Videos directory not found: {videos_dir}")
        return '<p class="video-fallback">Videos not yet generated. Run 05_visualize.py first.</p>'

    camera_videos = sorted(videos_dir.glob("cam_*_annotated.mp4"))
    if not camera_videos:
        camera_videos = sorted(videos_dir.glob("camera_*.mp4"))

    if camera_videos:
        html += '<div class="video-grid">\n'
        for video_path in camera_videos:
            rel_path = f"../outputs/videos/{video_path.name}"
            camera_id = video_path.stem.replace("camera_", "")
            html += f'''
            <div class="video-item">
                <h4>Camera {camera_id}</h4>
                <video controls width="100%" style="border-radius: 8px;">
                    <source src="{rel_path}" type="video/mp4">
                    Your browser does not support the video tag.
                </video>
            </div>
            '''
        html += '</div>\n'
    else:
        html += '<p class="video-fallback">No per-camera videos found.</p>'

    return html

def build_html_report(project_root):
    """Build complete HTML report."""
    try:
        logger.info("Starting report generation...")

        outputs_dir = project_root / "outputs"
        report_dir = project_root / "report"
        report_dir.mkdir(exist_ok=True)

        # Load metadata and summary
        meta_data = load_json(project_root / "data" / "processed" / "meta.json") or {}
        summary_data = load_json(outputs_dir / "eval" / "summary.json") or {}

        # Extract summary text
        summary_text = get_summary_text(meta_data, summary_data)

        # Encode images to base64 (images are in outputs/figs/)
        figs_dir = outputs_dir / "figs"
        images = {
            "tsne": encode_image_base64(figs_dir / "tsne_global_ids.png"),
            "timeline": encode_image_base64(figs_dir / "id_timeline.png"),
            "confusion": encode_image_base64(figs_dir / "confusion_global_vs_gt.png"),
            "per_camera": encode_image_base64(figs_dir / "per_camera_id_count.png"),
            "cluster_hist": encode_image_base64(figs_dir / "cluster_size_hist.png"),
        }

        # Build metrics table
        metrics_html = build_metrics_table_html(summary_data)

        # Build pipeline diagram
        pipeline_svg = build_pipeline_diagram_svg()

        # Build video grids
        headline_video_html = f'''
        <div class="headline-video">
            <h3>Multi-Camera Grid View</h3>
            <video controls width="100%" style="border-radius: 8px; background: #000;">
                <source src="../outputs/videos/multicam_grid.mp4" type="video/mp4">
                Your browser does not support the video tag.
            </video>
        </div>
        ''' if (outputs_dir / "videos" / "multicam_grid.mp4").exists() else '''
        <p class="video-fallback">Headline video not yet generated.</p>
        '''

        per_camera_videos = build_video_grid_html(outputs_dir)

        # Build image galleries
        def build_image_section(title, img_data, alt_text):
            if not img_data:
                return f'<p class="image-fallback">{alt_text} not found.</p>'
            return f'''
            <div class="image-section">
                <h4>{title}</h4>
                <img src="data:image/png;base64,{img_data}" alt="{alt_text}" class="report-image" />
            </div>
            '''

        # System info (with safe defaults)
        system_info = summary_data.get("system_info", {})
        gpu_info = system_info.get("gpu", "Not available")
        cuda_version = system_info.get("cuda_version", "Not available")
        total_runtime = system_info.get("total_runtime_seconds", 0)
        peak_vram = system_info.get("peak_vram_gb", "N/A")
        timestamp = datetime.now().isoformat()

        # Safely format runtime
        try:
            runtime_hours = f"{float(total_runtime)/3600:.1f}"
        except (ValueError, TypeError):
            total_runtime = "N/A"
            runtime_hours = "N/A"

        # Build full HTML
        html_content = f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Cross-Camera Re-ID Report</title>
    <style>
        :root {{
            --primary: #2a5ccc;
            --accent: #f39c12;
            --bg-dark: #1a1a1a;
            --bg-light: #f5f5f5;
            --text-light: #e0e0e0;
            --text-dark: #333;
            --border: #444;
        }}

        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            line-height: 1.6;
            color: var(--text-light);
            background: var(--bg-dark);
            padding: 20px;
        }}

        body.light-theme {{
            color: var(--text-dark);
            background: var(--bg-light);
        }}

        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}

        header {{
            margin-bottom: 40px;
            border-bottom: 2px solid var(--primary);
            padding-bottom: 20px;
        }}

        h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
            color: var(--accent);
        }}

        h2 {{
            font-size: 1.8em;
            margin-top: 30px;
            margin-bottom: 15px;
            color: var(--primary);
            border-left: 4px solid var(--accent);
            padding-left: 10px;
        }}

        h3 {{
            font-size: 1.3em;
            margin-top: 20px;
            margin-bottom: 10px;
            color: var(--text-light);
        }}

        h4 {{
            font-size: 1.1em;
            margin-bottom: 8px;
            color: var(--text-light);
        }}

        p {{
            margin-bottom: 15px;
            line-height: 1.8;
        }}

        .summary {{
            background: rgba(42, 92, 204, 0.1);
            border-left: 4px solid var(--primary);
            padding: 15px;
            margin-bottom: 30px;
            border-radius: 4px;
        }}

        .metrics-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            background: rgba(0, 0, 0, 0.3);
            border-radius: 8px;
            overflow: hidden;
        }}

        body.light-theme .metrics-table {{
            background: rgba(255, 255, 255, 0.5);
        }}

        .metrics-table thead {{
            background: var(--primary);
            color: white;
        }}

        .metrics-table th {{
            padding: 12px;
            text-align: left;
            font-weight: bold;
        }}

        .metrics-table td {{
            padding: 10px 12px;
            border-bottom: 1px solid var(--border);
        }}

        .metrics-table tbody tr:hover {{
            background: rgba(243, 156, 18, 0.1);
        }}

        .pipeline-diagram {{
            width: 100%;
            max-width: 900px;
            margin: 30px auto;
            display: block;
            background: rgba(0, 0, 0, 0.2);
            border-radius: 8px;
            padding: 20px;
        }}

        body.light-theme .pipeline-diagram {{
            background: rgba(200, 200, 200, 0.2);
        }}

        .headline-video {{
            margin: 30px 0;
            text-align: center;
        }}

        .headline-video video {{
            max-width: 100%;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        }}

        .video-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin: 30px 0;
        }}

        .video-item {{
            background: rgba(0, 0, 0, 0.4);
            padding: 12px;
            border-radius: 8px;
            overflow: hidden;
        }}

        body.light-theme .video-item {{
            background: rgba(200, 200, 200, 0.2);
        }}

        .video-item video {{
            width: 100%;
            display: block;
        }}

        .image-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 30px;
            margin: 30px 0;
        }}

        .image-section {{
            background: rgba(0, 0, 0, 0.3);
            padding: 15px;
            border-radius: 8px;
            overflow: hidden;
        }}

        body.light-theme .image-section {{
            background: rgba(200, 200, 200, 0.15);
        }}

        .report-image {{
            width: 100%;
            height: auto;
            border-radius: 4px;
            display: block;
        }}

        .video-fallback,
        .image-fallback {{
            color: #aaa;
            font-style: italic;
            padding: 20px;
            background: rgba(100, 100, 100, 0.2);
            border-radius: 4px;
            text-align: center;
        }}

        .reproducibility {{
            background: rgba(0, 0, 0, 0.5);
            border: 1px solid var(--border);
            padding: 20px;
            margin-top: 40px;
            border-radius: 8px;
            font-size: 0.9em;
        }}

        body.light-theme .reproducibility {{
            background: rgba(200, 200, 200, 0.2);
        }}

        .reproducibility-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-top: 15px;
        }}

        .repro-item {{
            border-left: 3px solid var(--accent);
            padding-left: 12px;
        }}

        .repro-label {{
            font-weight: bold;
            color: var(--accent);
            font-size: 0.85em;
        }}

        .theme-toggle {{
            position: fixed;
            bottom: 20px;
            right: 20px;
            background: var(--primary);
            color: white;
            border: none;
            padding: 10px 15px;
            border-radius: 50%;
            cursor: pointer;
            font-size: 1.2em;
            z-index: 1000;
        }}

        .theme-toggle:hover {{
            background: var(--accent);
        }}

        footer {{
            text-align: center;
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid var(--border);
            color: #888;
            font-size: 0.9em;
        }}

        @media (max-width: 768px) {{
            h1 {{ font-size: 1.8em; }}
            h2 {{ font-size: 1.4em; }}
            .image-grid {{ grid-template-columns: 1fr; }}
            .video-grid {{ grid-template-columns: 1fr; }}
            body {{ padding: 10px; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Cross-Camera Object Re-Identification Report</h1>
            <p style="color: var(--accent);">Multi-camera tracking and identity association</p>
        </header>

        <div class="summary">
            <p>{summary_text}</p>
        </div>

        {headline_video_html}

        <h2>Pipeline Architecture</h2>
        {pipeline_svg}
        <p style="text-align: center; color: #888; font-size: 0.9em; margin-top: 10px;">
            The pipeline processes each camera independently for detection and tracking,
            then uses learned embeddings to perform cross-camera association and global identity clustering.
        </p>

        <h2>Metrics</h2>
        {metrics_html}

        <h2>Per-Camera Results</h2>
        {per_camera_videos}

        <h2>Visualizations</h2>
        <div class="image-grid">
            {build_image_section("Global ID t-SNE", images["tsne"], "t-SNE embedding space")}
            {build_image_section("ID Timeline", images["timeline"], "ID timeline")}
            {build_image_section("Confusion Matrix", images["confusion"], "Confusion matrix")}
            {build_image_section("Per-Camera ID Count", images["per_camera"], "Per-camera ID distribution")}
            {build_image_section("Cluster Size Histogram", images["cluster_hist"], "Cluster size histogram")}
        </div>

        <div class="reproducibility">
            <h3>Reproducibility & System Info</h3>
            <div class="reproducibility-grid">
                <div class="repro-item">
                    <div class="repro-label">GPU</div>
                    <div>{gpu_info}</div>
                </div>
                <div class="repro-item">
                    <div class="repro-label">CUDA Version</div>
                    <div>{cuda_version}</div>
                </div>
                <div class="repro-item">
                    <div class="repro-label">Total Runtime</div>
                    <div>{total_runtime}s ({runtime_hours}h)</div>
                </div>
                <div class="repro-item">
                    <div class="repro-label">Peak VRAM</div>
                    <div>{peak_vram} GB</div>
                </div>
                <div class="repro-item">
                    <div class="repro-label">Report Generated</div>
                    <div>{timestamp}</div>
                </div>
            </div>
        </div>

        <footer>
            <p>Cross-Camera Object Re-Identification Pipeline</p>
            <p>For issues or questions, check logs/ directory for detailed execution logs.</p>
        </footer>
    </div>

    <button class="theme-toggle" onclick="document.body.classList.toggle('light-theme')">
        &#9680;
    </button>
</body>
</html>
'''

        # Write report
        report_path = report_dir / "index.html"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        logger.info(f"Report generated: {report_path}")
        log_progress(f"Report generated: {report_path}")
        return True

    except Exception as e:
        logger.error(f"Report generation failed: {e}")
        logger.error(traceback.format_exc())
        log_progress(f"Report generation FAILED: {e}")
        return False


def main():
    """Main entry point for report generation."""
    try:
        logger.info("=" * 80)
        logger.info("CROSS-CAMERA Re-ID PIPELINE - STEP 10: BUILD REPORT")
        logger.info("=" * 80)
        log_progress("Report generation started")

        success = build_html_report(PROJECT_ROOT)

        if success:
            logger.info("=" * 80)
            logger.info("REPORT GENERATION COMPLETED SUCCESSFULLY")
            logger.info("=" * 80)
            log_progress("Report generation completed successfully")
        else:
            logger.error("Report generation failed")
            log_progress("Report generation FAILED")

        return success

    except Exception as e:
        logger.error(f"Report generation failed: {e}")
        logger.error(traceback.format_exc())
        log_progress(f"Report generation FAILED: {e}")
        return False


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
