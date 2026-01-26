@echo off
REM Flask ALPR API Installation Script for Windows
REM Run this script to set up the Flask API

echo ====================================
echo  Flask ALPR API Setup
echo ====================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH
    echo Please install Python 3.8 or higher from python.org
    pause
    exit /b 1
)

echo [OK] Python found
echo.

REM Check if virtual environment exists
if exist ".venv" (
    echo [INFO] Virtual environment found
) else (
    echo [INFO] Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment
        pause
        exit /b 1
    )
    echo [OK] Virtual environment created
)
echo.

REM Activate virtual environment
echo [INFO] Activating virtual environment...
call .venv\Scripts\activate.bat
if errorlevel 1 (
    echo [ERROR] Failed to activate virtual environment
    pause
    exit /b 1
)
echo [OK] Virtual environment activated
echo.

REM Upgrade pip
echo [INFO] Upgrading pip...
python -m pip install --upgrade pip
echo.

REM Install requirements
echo [INFO] Installing dependencies...
echo This may take a few minutes...
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies
    echo.
    echo Try running manually:
    echo   .venv\Scripts\activate
    echo   pip install -r requirements.txt
    pause
    exit /b 1
)
echo [OK] Dependencies installed
echo.

REM Create .env file if it doesn't exist
if not exist ".env" (
    echo [INFO] Creating .env file from template...
    copy .env.example .env >nul
    echo [OK] .env file created
    echo [INFO] Please edit .env file with your configuration
) else (
    echo [INFO] .env file already exists
)
echo.

REM Create directories
echo [INFO] Creating required directories...
if not exist "uploads" mkdir uploads
if not exist "results" mkdir results
if not exist "outputs" mkdir outputs
if not exist "logs" mkdir logs
echo [OK] Directories created
echo.

REM Check for model file
if exist "best.pt" (
    echo [OK] Model file found: best.pt
) else (
    echo [WARNING] Model file not found: best.pt
    echo Please place your YOLOv8 model weights at: best.pt
)
echo.

echo ====================================
echo  Installation Complete!
echo ====================================
echo.
echo Next steps:
echo   1. Edit .env file with your settings (optional)
echo   2. Place your model file at: best.pt
echo   3. Start the server:
echo.
echo      .venv\Scripts\activate
echo      python start_api.py
echo.
echo Or use the start_server.bat script
echo.
pause
