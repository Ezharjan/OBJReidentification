#!/usr/bin/env bash
#
# Cross-Camera Object Re-Identification Pipeline
# Complete execution script with error handling and logging
#

set -euo pipefail

# Source conda activation
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cg

# Change to script directory
cd "$(dirname "$0")"

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Ensure logs directory exists
mkdir -p logs

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Cross-Camera Object Re-ID Pipeline${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Function to run a step
run_step() {
    local step_num=$1
    local step_name=$2
    local script=$3
    local log_file=$4

    echo -e "${YELLOW}[${step_num}] Running: ${step_name}${NC}"
    echo "  Script: ${script}"
    echo "  Log: ${log_file}"

    if python "${script}" 2>&1 | tee -a "${log_file}"; then
        echo -e "${GREEN}✓ ${step_name} completed successfully${NC}"
    else
        echo -e "${RED}✗ ${step_name} failed${NC}"
        echo "  Check ${log_file} for details"
        exit 1
    fi
    echo ""
}

# Execute pipeline steps
run_step "00" "Setup" "src/00_setup.py" "logs/00_setup.log"
run_step "01" "Download Data" "src/01_download_data.py" "logs/01_download.log"
run_step "02" "Prepare Data" "src/02_prepare_data.py" "logs/02_prepare.log"
run_step "03" "Run Tracking" "src/03_run_tracking.py" "logs/03_tracking.log"
run_step "04" "Cross-Camera ReID" "src/04_cross_cam_reid.py" "logs/04_reid.log"
run_step "05" "Visualize" "src/05_visualize.py" "logs/05_viz.log"
run_step "06" "Evaluate" "src/06_evaluate.py" "logs/06_eval.log"
run_step "07" "Build Report" "src/build_report.py" "logs/07_report.log"

echo -e "${BLUE}========================================${NC}"
echo -e "${GREEN}✅ PIPELINE COMPLETE${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""
echo -e "${YELLOW}📊 Report Location:${NC}"
echo "  file://$(pwd)/report/index.html"
echo ""
echo -e "${YELLOW}📋 Outputs:${NC}"
echo "  - Videos: outputs/videos/"
echo "  - Images: outputs/*.png"
echo "  - Metrics: outputs/summary.json"
echo ""
echo -e "${YELLOW}📝 Logs:${NC}"
echo "  - All logs: logs/*.log"
echo "  - Progress: logs/PROGRESS.log"
echo ""
echo "Opening report in default browser..."
if command -v xdg-open &> /dev/null; then
    xdg-open "file://$(pwd)/report/index.html"
elif command -v open &> /dev/null; then
    open "file://$(pwd)/report/index.html"
else
    echo "Please open report/index.html manually in your web browser."
fi
