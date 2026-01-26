# ALPR System User Guide

## Complete Guide for Webcam Detection with Laravel Integration

This guide explains how to use the Automatic License Plate Recognition (ALPR) system for real-time webcam detection with Laravel integration.

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Installation](#installation)
3. [Configuration](#configuration)
4. [Starting the Flask API Server](#starting-the-flask-api-server)
5. [Running Webcam Detection](#running-webcam-detection)
6. [Laravel Integration](#laravel-integration)
7. [API Reference](#api-reference)
8. [Troubleshooting](#troubleshooting)

---

## System Overview

### Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Webcam    │────▶│  Flask API  │────▶│   Laravel   │
│  Detection  │     │  (Port 5000)│     │   Webhook   │
└─────────────┘     └─────────────┘     └─────────────┘
       │                   │                    │
       │                   │                    │
  Captures frames    YOLOv8 Detection    Stores in DB
                     + OCR Processing
```

### Components

| Component | Description |
|-----------|-------------|
| **Flask API** | REST API that handles detection requests using YOLOv8 + EasyOCR |
| **Webcam Script** | Captures frames and sends to Flask API for processing |
| **Laravel App** | Receives detection results via webhook and stores in database |

---

## Installation

### Prerequisites

- Python 3.9 or higher
- NVIDIA GPU (optional but recommended for faster detection)
- Webcam or IP camera
- Laravel application (for receiving results)

### Step 1: Clone and Setup Environment

```powershell
# Navigate to project directory
cd D:\kepstone\test\Automatic_Number_Plate_Detection_Recognition_YOLOv8

# Create virtual environment (if not exists)
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1
```

### Step 2: Install Dependencies

```powershell
# Install all requirements
pip install -r requirements.txt

# For CUDA/GPU support (NVIDIA RTX):
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

# For CPU-only:
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cpu
```

### Step 3: Verify Model File

Ensure the trained YOLOv8 model exists:

```powershell
# Check if model exists
Test-Path "best.pt"

# If not, place your trained model at:
# D:\kepstone\test\Automatic_Number_Plate_Detection_Recognition_YOLOv8\best.pt
```

---

## Configuration

### Create Environment File

Create a `.env` file from the example:

```powershell
copy .env.example .env
```

### Edit `.env` Configuration

```bash
# ======================
# Model Settings
# ======================
MODEL_PATH=ultralytics/yolo/v8/detect/best.pt   # Or just 'best.pt' if in root
DEVICE=                           # Leave empty for auto-detect, or 'cpu' / 'cuda'

# ======================
# Detection Thresholds
# ======================
CONF_THRESHOLD=0.25               # Confidence threshold (0.0-1.0)
IOU_THRESHOLD=0.7                 # IoU threshold for NMS

# ======================
# Flask Server Settings
# ======================
FLASK_HOST=0.0.0.0                # Listen on all interfaces
FLASK_PORT=5000                   # API port
FLASK_ENV=development             # development / production

# ======================
# Laravel Integration
# ======================
LARAVEL_WEBHOOK_URL=http://localhost:8000/api/alpr/webhook
LARAVEL_TIMEOUT=30

# ======================
# Security (REQUIRED for production)
# ======================
SECRET_KEY=your-secret-key-here   # Generate with: python -c "import secrets; print(secrets.token_hex(32))"
```

### Generate Secret Key (Production)

```powershell
python -c "import secrets; print(secrets.token_hex(32))"
```

---

## Starting the Flask API Server

### Option 1: Using the Start Script

```powershell
python start_api.py
```

### Option 2: Direct Start

```powershell
python app.py
```

### Option 3: Using the Batch File

```powershell
.\start_server.bat
```

### Verify Server is Running

```powershell
# Check health endpoint
curl http://localhost:5000/health
```

Expected response:
```json
{
  "status": "healthy",
  "service": "ALPR API",
  "version": "2.0.0",
  "model_loaded": true,
  "device": "cuda",
  "pipeline_enabled": true
}
```

---

## Running Webcam Detection

### Basic Usage

```powershell
# Start webcam detection with default settings
python run_webcam_detection.py
```

### Command Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `--camera, -c` | 0 | Camera ID (0 = default webcam) |
| `--flask-url, -f` | http://localhost:5000 | Flask API URL |
| `--interval, -i` | 1.0 | Seconds between detections |
| `--cooldown` | 30.0 | Duplicate detection cooldown (seconds) |
| `--confidence` | 0.7 | Minimum confidence threshold |
| `--no-laravel` | False | Disable sending to Laravel |
| `--save-frames` | False | Save frames with detections |
| `--no-show` | False | Disable preview window |
| `--width` | 1280 | Frame width |
| `--height` | 720 | Frame height |
| `--output-dir, -o` | webcam_captures | Output directory for saved frames |

### Examples

```powershell
# Use second camera with 2-second interval
python run_webcam_detection.py --camera 1 --interval 2.0

# Save detected frames and increase cooldown
python run_webcam_detection.py --save-frames --cooldown 60

# Connect to remote Flask API
python run_webcam_detection.py --flask-url http://192.168.1.100:5000

# Run without preview window (headless)
python run_webcam_detection.py --no-show

# High confidence only, no Laravel
python run_webcam_detection.py --confidence 0.9 --no-laravel
```

### Keyboard Controls

While the detection window is active:

| Key | Action |
|-----|--------|
| `q` | Quit the application |
| `s` | Force send current frame for detection |

### Understanding the Display

The preview window shows:
- **Green boxes**: Detected license plates with text and confidence
- **Stats overlay**: Plates detected, detections sent, duplicates skipped, API errors

---

## Laravel Integration

### Step 1: Copy Laravel Files

Copy the example files to your Laravel project:

```powershell
# Controller
copy laravel_example\AlprController.php C:\path\to\laravel\app\Http\Controllers\

# Model  
copy laravel_example\PlateDetection.php C:\path\to\laravel\app\Models\

# Migration
copy laravel_example\create_plate_detections_table.php C:\path\to\laravel\database\migrations\2026_01_23_000000_create_plate_detections_table.php
```

### Step 2: Add Routes

Add to your Laravel `routes/api.php`:

```php
use App\Http\Controllers\AlprController;

Route::prefix('alpr')->group(function () {
    // Webhook endpoint (receives detections from Flask)
    Route::post('/webhook', [AlprController::class, 'webhook']);
    
    // Query endpoints
    Route::get('/detections', [AlprController::class, 'index']);
    Route::get('/detections/{id}', [AlprController::class, 'show']);
    Route::get('/search', [AlprController::class, 'search']);
    
    // Statistics
    Route::get('/stats', [AlprController::class, 'stats']);
});
```

### Step 3: Run Migrations

```powershell
cd C:\path\to\laravel
php artisan migrate
```

### Step 4: Configure Flask to Send to Laravel

Update your `.env` file:

```bash
LARAVEL_WEBHOOK_URL=http://localhost:8000/api/alpr/webhook
```

### Step 5: Test the Integration

```powershell
# Test webhook directly
curl -X POST http://localhost:8000/api/alpr/webhook `
  -H "Content-Type: application/json" `
  -d '{
    "timestamp": "2026-01-23T10:30:00",
    "total_detections": 1,
    "detections": [{
      "plate_text": "ABC1234",
      "confidence": 0.95,
      "bbox": {"x1": 100, "y1": 200, "x2": 300, "y2": 250}
    }]
  }'
```

### Laravel Controller Reference

The `AlprController` provides these endpoints:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/alpr/webhook` | POST | Receive detections from Flask |
| `/api/alpr/detections` | GET | List all detections |
| `/api/alpr/detections/{id}` | GET | Get specific detection |
| `/api/alpr/search?plate=ABC` | GET | Search by plate text |
| `/api/alpr/stats` | GET | Detection statistics |

---

## API Reference

### Health Check

```
GET /health
```

Response:
```json
{
  "status": "healthy",
  "service": "ALPR API",
  "version": "2.0.0",
  "model_loaded": true,
  "device": "cuda",
  "pipeline_enabled": true,
  "rate_limiting": false
}
```

### Single Image Detection

```
POST /api/v1/detect
Content-Type: multipart/form-data
```

Parameters:
| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `file` | File | Required | Image file (jpg, png, bmp, webp) |
| `format` | String | json | Response format: `json` or `csv` |
| `save_local` | Boolean | true | Save results locally |
| `send_laravel` | Boolean | false | Send to Laravel webhook |
| `save_image` | Boolean | true | Save annotated image |

Example:
```powershell
curl -X POST http://localhost:5000/api/v1/detect `
  -F "file=@test_image.jpg" `
  -F "format=json" `
  -F "send_laravel=true"
```

Response:
```json
{
  "result_id": "550e8400-e29b-41d4-a716-446655440000",
  "timestamp": "2026-01-23T10:30:00.000000",
  "source_image": "550e8400_20260123_103000_test_image.jpg",
  "total_detections": 2,
  "unique_plates": 2,
  "processing_time_ms": 245.5,
  "detections": [
    {
      "plate_text": "ABC1234",
      "confidence": 0.9542,
      "bbox": {
        "x1": 120.5,
        "y1": 340.2,
        "x2": 420.8,
        "y2": 390.5
      },
      "track_id": 1,
      "is_finalized": true
    }
  ],
  "saved_locally": true,
  "sent_to_laravel": true
}
```

### Video Detection

```
POST /api/v1/detect/video
Content-Type: multipart/form-data
```

Parameters:
| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `file` | File | Required | Video file (mp4, avi, mov, mkv) |
| `format` | String | json | Response format |
| `skip_frames` | Integer | 1 | Process every Nth frame |
| `send_laravel` | Boolean | false | Send to Laravel |

### Batch Detection

```
POST /api/v1/detect/batch
Content-Type: multipart/form-data
```

Send multiple images as `files[]`.

### Retrieve Results

```
GET /api/v1/results/{result_id}?format=json
```

---

## Troubleshooting

### Common Issues

#### 1. "Flask API is not available"

**Cause**: Flask server is not running.

**Solution**:
```powershell
# Start Flask API first
python start_api.py

# Then run webcam detection
python run_webcam_detection.py
```

#### 2. "Failed to open camera"

**Cause**: Camera ID is wrong or camera is in use.

**Solution**:
```powershell
# Try different camera IDs
python run_webcam_detection.py --camera 0
python run_webcam_detection.py --camera 1

# Check available cameras
python -c "import cv2; print([i for i in range(10) if cv2.VideoCapture(i).isOpened()])"
```

#### 3. "Model file not found"

**Cause**: `best.pt` is missing.

**Solution**:
- Place your trained YOLOv8 model at `best.pt` in the project root
- Or update `MODEL_PATH` in `.env`

#### 4. "CUDA out of memory"

**Cause**: GPU memory exhausted.

**Solution**:
```powershell
# Use CPU instead
$env:DEVICE="cpu"
python start_api.py

# Or reduce image size in config
```

#### 5. Laravel not receiving detections

**Cause**: Webhook URL misconfigured or Laravel not running.

**Solution**:
```powershell
# Test webhook manually
curl -X POST http://localhost:8000/api/alpr/webhook `
  -H "Content-Type: application/json" `
  -d '{"test": true}'

# Check Laravel logs
php artisan serve --host=0.0.0.0 --port=8000
```

#### 6. Low detection accuracy

**Cause**: Camera quality or lighting issues.

**Solution**:
- Improve lighting conditions
- Position camera for optimal plate visibility
- Lower confidence threshold: `--confidence 0.5`
- Use higher resolution: `--width 1920 --height 1080`

### Performance Optimization

#### For faster detection:
```powershell
# Increase detection interval
python run_webcam_detection.py --interval 2.0

# Use GPU
$env:DEVICE="cuda"
python start_api.py
```

#### For higher accuracy:
```powershell
# Higher resolution
python run_webcam_detection.py --width 1920 --height 1080

# Higher confidence threshold
python run_webcam_detection.py --confidence 0.8
```

### Logs Location

- Flask API logs: `logs/app.log`
- Detection results: `results/` directory
- Saved frames: `webcam_captures/` directory

---

## Quick Start Checklist

1. ✅ Activate virtual environment: `.\.venv\Scripts\Activate.ps1`
2. ✅ Configure `.env` file with Laravel webhook URL
3. ✅ Start Flask API: `python start_api.py`
4. ✅ Verify health: `curl http://localhost:5000/health`
5. ✅ Start Laravel: `php artisan serve`
6. ✅ Run webcam detection: `python run_webcam_detection.py`

---

## Support

For issues and feature requests, please check:
- `README.md` - General project information
- `API_README.md` - Detailed API documentation
- `FLASK_API_GUIDE.md` - Flask API specifics
- `laravel_example/LARAVEL_INTEGRATION.md` - Laravel setup details
