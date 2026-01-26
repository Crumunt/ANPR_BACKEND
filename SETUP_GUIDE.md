# Complete Setup Guide: ALPR with Laravel Integration

This guide covers everything you need to start the ALPR application, detect license plates via webcam or video, and send results to your Laravel backend.

---

## Prerequisites

- Python 3.8+ installed
- Virtual environment activated
- Webcam (for webcam detection)
- Laravel application running (for webhook integration)
- Model weights file (`best.pt`)

---

## Step 1: Initial Setup (One-Time)

### 1.1 Activate Virtual Environment

Your virtual environment is already activated. If you need to activate it again:

```powershell
& D:\kepstone\test\Automatic_Number_Plate_Detection_Recognition_YOLOv8\.venv\Scripts\Activate.ps1
```

### 1.2 Install Dependencies

```powershell
pip install -r requirements.txt
```

### 1.3 Download Model Weights (if not present)

```powershell
gdown "https://drive.google.com/uc?id=1dIyJooVaowaNUj0R1Q-HUnu-utiGsEj8&confirm=t"
```

This downloads `best.pt` to the project root.

### 1.4 Configure Environment Variables

Create a `.env` file in the project root:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set your Laravel webhook URL:

```ini
# Laravel Integration
LARAVEL_WEBHOOK_URL=http://localhost:8000/api/alpr/webhook
LARAVEL_TIMEOUT=30

# Model Settings
MODEL_PATH=best.pt
DEVICE=  # Leave empty for auto-detect (GPU/CPU)

# Detection Thresholds
CONF_THRESHOLD=0.25
IOU_THRESHOLD=0.7

# Server Settings
FLASK_HOST=0.0.0.0
FLASK_PORT=5000
FLASK_DEBUG=False
```

---

## Step 2: Setup Laravel Backend (One-Time)

### 2.1 Copy Laravel Files

Copy files from `laravel_example/` to your Laravel project:

```bash
# In your Laravel project
cp /path/to/laravel_example/AlprController.php app/Http/Controllers/
cp /path/to/laravel_example/PlateDetection.php app/Models/
cp /path/to/laravel_example/create_plate_detections_table.php database/migrations/2026_01_25_000000_create_plate_detections_table.php
```

### 2.2 Add Routes

Add to your Laravel `routes/api.php`:

```php
use App\Http\Controllers\AlprController;

Route::prefix('alpr')->group(function () {
    Route::post('/webhook', [AlprController::class, 'webhook']);
    Route::get('/detections', [AlprController::class, 'index']);
    Route::get('/detections/{id}', [AlprController::class, 'show']);
    Route::get('/search', [AlprController::class, 'search']);
});
```

### 2.3 Run Laravel Migrations

```bash
php artisan migrate
```

### 2.4 Start Laravel Application

```bash
php artisan serve
# Or if using Valet, Homestead, etc., ensure it's running
```

Your Laravel app should be accessible at `http://localhost:8000` (or your configured URL).

---

## Step 3: Start the Flask ALPR API

### Option A: Using the startup script (Recommended)

```powershell
python start_api.py
```

### Option B: Direct Flask app

```powershell
python app.py
```

### Option C: Using the batch file

```powershell
.\start_server.bat
```

**Expected Output:**
```
INFO - Starting Flask ALPR API Server...
INFO - Loading YOLO model from: best.pt
INFO - Model loaded successfully
INFO - Device: cuda (or cpu)
INFO - Flask API running on http://0.0.0.0:5000
```

### Verify API is Running

Open a new terminal and test the health endpoint:

```powershell
curl http://localhost:5000/health
```

Expected response:
```json
{
  "status": "healthy",
  "service": "ALPR API",
  "version": "1.0.0",
  "model_loaded": true,
  "device": "cuda"
}
```

---

## Step 4: Detect License Plates

### Option A: Webcam Detection (Real-time with Laravel Integration)

#### Basic usage (sends to Laravel automatically):

```powershell
python run_webcam_detection.py
```

#### With custom options:

```powershell
# Use camera 0, save detection frames, show preview
python run_webcam_detection.py --camera 0 --save-frames --show

# Use camera 1, custom Flask URL
python run_webcam_detection.py --camera 1 --flask-url http://localhost:5000

# Adjust detection interval and confidence threshold
python run_webcam_detection.py --interval 2.0 --confidence 0.8

# Disable Laravel integration (local only)
python run_webcam_detection.py --no-laravel
```

**Available options:**
- `--camera` - Camera ID (default: 0)
- `--flask-url` - Flask API URL (default: http://localhost:5000)
- `--interval` - Seconds between detections (default: 1.0)
- `--cooldown` - Duplicate cooldown in seconds (default: 30.0)
- `--confidence` - Minimum confidence threshold (default: 0.7)
- `--save-frames` - Save frames with detections
- `--show` - Show preview window (default: enabled)
- `--no-show` - Disable preview window
- `--no-laravel` - Disable sending to Laravel
- `--output-dir` - Directory for saved frames (default: webcam_captures)

**What happens:**
1. Opens your webcam
2. Captures frames every 1 second (configurable)
3. Sends to Flask API for detection
4. Flask API automatically forwards to Laravel webhook
5. Prevents duplicate sends (30-second cooldown per plate)
6. Shows live preview with detected plates
7. Press `q` or `Ctrl+C` to stop

---

### Option B: Video File Detection (with Laravel Integration)

#### Using Flask API endpoint:

```powershell
curl -X POST http://localhost:5000/api/v1/detect/video `
  -F "file=@path/to/video.mp4" `
  -F "send_laravel=true" `
  -F "format=json"
```

#### Using Python requests:

```python
import requests

url = "http://localhost:5000/api/v1/detect/video"
files = {'file': open('video.mp4', 'rb')}
data = {
    'send_laravel': 'true',
    'format': 'json',
    'save_local': 'true'
}

response = requests.post(url, files=files, data=data)
print(response.json())
```

---

### Option C: Single Image Detection (with Laravel Integration)

#### Using cURL:

```powershell
curl -X POST http://localhost:5000/api/v1/detect `
  -F "file=@path/to/image.jpg" `
  -F "send_laravel=true" `
  -F "format=json"
```

#### Using Python:

```python
import requests

url = "http://localhost:5000/api/v1/detect"
files = {'file': open('image.jpg', 'rb')}
data = {'send_laravel': 'true', 'format': 'json'}

response = requests.post(url, files=files, data=data)
print(response.json())
```

---

### Option D: Batch Image Detection

```powershell
curl -X POST http://localhost:5000/api/v1/detect/batch `
  -F "files[]=@image1.jpg" `
  -F "files[]=@image2.jpg" `
  -F "files[]=@image3.jpg" `
  -F "send_laravel=true" `
  -F "format=json"
```

---

## Step 5: Verify Laravel Integration

### Check Laravel received the data:

```bash
# In your Laravel project
php artisan tinker
```

```php
// Check recent detections
\App\Models\PlateDetection::latest()->first();

// Search for a specific plate
\App\Models\PlateDetection::where('plate_text', 'ABC1234')->get();

// Count total detections
\App\Models\PlateDetection::count();
```

### Or use Laravel API endpoints:

```powershell
# Get all detections
curl http://localhost:8000/api/alpr/detections

# Search for specific plate
curl "http://localhost:8000/api/alpr/search?plate=ABC1234"

# Get specific detection
curl http://localhost:8000/api/alpr/detections/1
```

---

## Complete Workflow Example

### Scenario: Real-time webcam detection with Laravel integration

1. **Start Laravel backend:**
   ```bash
   php artisan serve
   # Running on http://localhost:8000
   ```

2. **Start Flask API:**
   ```powershell
   python start_api.py
   # Running on http://localhost:5000
   ```

3. **Verify connectivity:**
   ```powershell
   curl http://localhost:5000/health
   curl http://localhost:8000/api/alpr/detections
   ```

4. **Start webcam detection:**
   ```powershell
   python run_webcam_detection.py --save-frames --confidence 0.75
   ```

5. **Monitor results:**
   - Watch live preview window for detections
   - Check Flask API terminal for logs
   - Check Laravel logs: `storage/logs/laravel.log`
   - Query Laravel database for saved detections

6. **Stop detection:**
   - Press `q` in preview window, or
   - Press `Ctrl+C` in terminal

---

## Troubleshooting

### Flask API won't start

**Error:** `Model file not found: best.pt`
```powershell
# Download model weights
gdown "https://drive.google.com/uc?id=1dIyJooVaowaNUj0R1Q-HUnu-utiGsEj8&confirm=t"
```

**Error:** `CUDA not available`
- Set `DEVICE=cpu` in `.env` if you don't have a GPU
- Or install CUDA-enabled PyTorch

### Webcam detection issues

**Error:** `Failed to open camera 0`
```powershell
# Try different camera ID
python run_webcam_detection.py --camera 1
```

**Error:** `Cannot connect to Flask API`
- Ensure Flask API is running on the correct port
- Check firewall settings
- Verify URL: `--flask-url http://localhost:5000`

### Laravel integration issues

**Error:** `Laravel webhook failed`
- Check `LARAVEL_WEBHOOK_URL` in `.env`
- Ensure Laravel is running and accessible
- Check Laravel logs for webhook errors
- Test webhook manually:
  ```powershell
  curl -X POST http://localhost:8000/api/alpr/webhook `
    -H "Content-Type: application/json" `
    -d '{"timestamp":"2026-01-25T10:00:00","total_detections":1,"detections":[{"plate_text":"TEST123","confidence":0.95}]}'
  ```

### No plates detected

- Check camera focus and lighting
- Lower confidence threshold: `--confidence 0.5`
- Increase detection interval: `--interval 0.5`
- Ensure model weights are correct
- Verify image quality (clear, well-lit plates)

---

## Testing with Postman

Import the Postman collection:
```
File → Import → ALPR_API.postman_collection.json
```

Available requests:
- Health Check
- Single Image Detection
- Batch Image Detection  
- Video Processing
- With/Without Laravel integration

---

## Production Deployment Tips

1. **Use environment variables:**
   - Never hardcode sensitive values
   - Use `.env` file (not committed to git)

2. **Set proper thresholds:**
   - `CONF_THRESHOLD=0.25` (detection confidence)
   - `IOU_THRESHOLD=0.7` (overlap threshold)
   - Webcam confidence: `0.7` or higher

3. **Configure logging:**
   - Set `LOG_LEVEL=INFO` in production
   - Monitor `logs/app.log`
   - Check Laravel logs regularly

4. **Security:**
   - Change `SECRET_KEY` in `.env`
   - Set `FLASK_DEBUG=False` in production
   - Use HTTPS for Laravel webhook
   - Add authentication to API endpoints

5. **Performance:**
   - Use GPU if available (`DEVICE=cuda`)
   - Adjust detection intervals for load management
   - Consider queue system for video processing

---

## Quick Reference Commands

```powershell
# Start everything
python start_api.py                          # Terminal 1: Flask API
php artisan serve                             # Terminal 2: Laravel (in Laravel project)
python run_webcam_detection.py               # Terminal 3: Webcam detection

# Test single image
curl -X POST http://localhost:5000/api/v1/detect -F "file=@test.jpg" -F "send_laravel=true"

# Test video
curl -X POST http://localhost:5000/api/v1/detect/video -F "file=@video.mp4" -F "send_laravel=true"

# Check health
curl http://localhost:5000/health

# View Laravel detections
curl http://localhost:8000/api/alpr/detections
```

---

## Support

- Flask API Documentation: [API_README.md](API_README.md)
- Laravel Integration: [laravel_example/LARAVEL_INTEGRATION.md](laravel_example/LARAVEL_INTEGRATION.md)
- User Guide: [USER_GUIDE.md](USER_GUIDE.md)
- Migration Guide: [MIGRATION_GUIDE.md](MIGRATION_GUIDE.md)

For issues, check the logs:
- Flask: `logs/app.log`
- Laravel: `storage/logs/laravel.log`
- Terminal output for real-time debugging
