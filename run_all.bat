@echo off
REM ============================================================
REM Cross-Camera Object Re-Identification Pipeline
REM Complete execution script for Windows with conda env "cg"
REM ============================================================

setlocal enabledelayedexpansion

REM Change to script directory
cd /d "%~dp0"

REM Activate conda environment
call conda activate cg
if errorlevel 1 (
    echo [ERROR] Failed to activate conda environment "cg".
    echo Make sure conda is installed and "cg" environment exists.
    exit /b 1
)

REM Fix duplicate OpenMP runtime (common with conda + PyTorch + NumPy/MKL)
set KMP_DUPLICATE_LIB_OK=TRUE
set OMP_NUM_THREADS=1

REM Ensure logs directory exists
if not exist "logs" mkdir logs

echo ========================================
echo  Cross-Camera Object Re-ID Pipeline
echo ========================================
echo.

REM ---- Step 00: Setup ----
echo [00] Running: Setup...
python src\00_setup.py > logs\00_setup_console.log 2>&1
if !errorlevel! neq 0 (
    echo [FAILED] Setup failed. Check logs\00_setup.log
    type logs\00_setup_console.log
    exit /b 1
)
echo [OK] Setup completed.
echo.

REM ---- Step 01: Download Data ----
echo [01] Running: Download Data...
python src\01_download_data.py > logs\01_download_console.log 2>&1
if !errorlevel! neq 0 (
    echo [FAILED] Download failed. Check logs\01_download.log
    type logs\01_download_console.log
    exit /b 1
)
echo [OK] Download completed.
echo.

REM ---- Step 02: Prepare Data ----
echo [02] Running: Prepare Data...
python src\02_prepare_data.py > logs\02_prepare_console.log 2>&1
if !errorlevel! neq 0 (
    echo [FAILED] Data preparation failed. Check logs\02_prepare.log
    type logs\02_prepare_console.log
    exit /b 1
)
echo [OK] Data preparation completed.
echo.

REM ---- Step 03: Run Tracking ----
echo [03] Running: Per-Camera Tracking (GPU intensive, may take a while)...
python src\03_run_tracking.py > logs\03_tracking_console.log 2>&1
if !errorlevel! neq 0 (
    echo [FAILED] Tracking failed. Check logs\03_tracking.log
    type logs\03_tracking_console.log
    exit /b 1
)
echo [OK] Tracking completed.
echo.

REM ---- Step 04: Cross-Camera ReID ----
echo [04] Running: Cross-Camera ReID...
python src\04_cross_cam_reid.py > logs\04_reid_console.log 2>&1
if !errorlevel! neq 0 (
    echo [FAILED] Cross-camera ReID failed. Check logs\04_reid.log
    type logs\04_reid_console.log
    exit /b 1
)
echo [OK] Cross-camera ReID completed.
echo.

REM ---- Step 05: Visualize ----
echo [05] Running: Visualization...
python src\05_visualize.py > logs\05_viz_console.log 2>&1
if !errorlevel! neq 0 (
    echo [FAILED] Visualization failed. Check logs\05_viz.log
    type logs\05_viz_console.log
    exit /b 1
)
echo [OK] Visualization completed.
echo.

REM ---- Step 06: Evaluate ----
echo [06] Running: Evaluation...
python src\06_evaluate.py > logs\06_eval_console.log 2>&1
if !errorlevel! neq 0 (
    echo [FAILED] Evaluation failed. Check logs\06_eval.log
    type logs\06_eval_console.log
    exit /b 1
)
echo [OK] Evaluation completed.
echo.

REM ---- Step 07: Build Report ----
echo [07] Running: Build Report...
python src\build_report.py > logs\07_report_console.log 2>&1
if !errorlevel! neq 0 (
    e