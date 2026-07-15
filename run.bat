@echo off
REM ============================================================
REM  AI Vision Console — Windows launcher
REM  Creates a virtual environment (first run only), installs
REM  dependencies, and starts the server + opens the browser.
REM ============================================================

setlocal

if not exist ".venv" (
    echo [setup] Creating virtual environment...
    python -m venv .venv
)

call .venv\Scripts\activate.bat

echo [setup] Installing dependencies (first run only, this can take a few minutes)...
pip install --upgrade pip >nul
pip install -r requirements.txt

if not exist "backend\models\saved\digit_cnn.pth" (
    echo.
    echo [setup] Custom digit model not found. Training it now ^(~2-4 min on CPU^)...
    python -m backend.models.train_digit_model
)

echo.
echo [run] Starting AI Vision Console...
python -m backend.main

pause
