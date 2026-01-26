@echo off
REM Start Flask ALPR API Server

echo Starting Flask ALPR API Server...
echo.

REM Check if virtual environment exists
if not exist ".venv" (
    echo [ERROR] Virtual environment not found
    echo Please run install.bat first
    pause
    exit /b 1
)

REM Activate virtual environment
call .venv\Scripts\activate.bat

REM Start server
python start_api.py

pause
