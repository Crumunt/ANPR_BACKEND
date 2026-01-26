# 🚀 Flask ALPR API - Quick Start Guide

## What Was Created

This project has been converted into a **Flask REST API** for license plate detection and recognition with full Laravel integration support.

### ✅ New Files Created

```
📁 Project Root
├── app.py                          # Main Flask API application
├── alpr_service.py                 # ALPR service wrapper
├── config.py                       # Configuration settings
├── start_api.py                    # Server startup script
├── test_api.py                     # API testing script
├── .env.example                    # Environment variables template
├── API_README.md                   # Complete API documentation
│
├── 📁 laravel_example/             # Laravel integration files
│   ├── AlprController.php          # Laravel controller
│   ├── PlateDetection.php          # Laravel model
│   ├── create_plate_detections_table.php  # Migration
│   ├── api_routes.php              # Routes definition
│   └── LARAVEL_INTEGRATION.md      # Integration guide
│
├── 📁 uploads/                     # Uploaded images/videos (auto-created)
├── 📁 results/                     # JSON/CSV results (auto-created)
├── 📁 outputs/                     # Annotated images/videos (auto-created)
└── 📁 logs/                        # Application logs (auto-created)
```

### ✅ Updated Files

- `requirements.txt` - Added Flask, Flask-CORS, and all missing dependencies

## 🎯 Features

- ✅ **Single Image Detection** - Process individual images
- ✅ **Batch Processing** - Handle multiple images at once  
- ✅ **Video Processing** - Detect plates in video files
- ✅ **JSON Output** - Structured JSON responses
- ✅ **CSV Output** - Export results to CSV format
- ✅ **Local Storage** - Save results for testing and audit
- ✅ **Laravel Integration** - Send results via webhook to Laravel
- ✅ **GPU/CPU Support** - Automatic device detection
- ✅ **CORS Enabled** - Ready for cross-origin requests

## 🚀 Quick Start (3 Steps)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure (Optional)

Copy the example environment file and modify as needed:

```bash
cp .env.example .env
# Edit .env with your settings (or use defaults)
```

### 3. Start the Server

```bash
python start_api.py
```

The API will be available at `http://localhost:5000`

## 📝 Basic Usage Examples

### Using cURL

**Detect plates in an image:**
```bash
curl -X POST http://localhost:5000/api/v1/detect \
  -F "file=@image.jpg" \
  -F "format=json"
```

**Get CSV output:**
```bash
curl -X POST http://localhost:5000/api/v1/detect \
  -F "file=@image.jpg" \
  -F "format=csv" > results.csv
```

**Process video:**
```bash
curl -X POST http://localhost:5000/api/v1/detect/video \
  -F "file=@video.mp4" \
  -F "skip_frames=5"
```

### Using Python

```python
import requests

# Detect in single image
url = "http://localhost:5000/api/v1/detect"
files = {'file': open('car.jpg', 'rb')}
data = {'format': 'json', 'save_local': 'true'}

response = requests.post(url, files=files, data=data)
print(response.json())
```

### Using Postman

1. Create POST request to `http://localhost:5000/api/v1/detect`
2. Go to "Body" → "form-data"
3. Add key `file` (type: File) → select image
4. Add key `format` → value `json`
5. Click "Send"

## 🔗 Laravel Integration

### Quick Laravel Setup

1. **Copy Laravel files to your project:**
```bash
cp laravel_example/AlprController.php app/Http/Controllers/
cp laravel_example/PlateDetection.php app/Models/
```

2. **Add routes to `routes/api.php`:**
```php
use App\Http\Controllers\AlprController;

Route::post('/alpr/webhook', [AlprController::class, 'webhook']);
```

3. **Run migration:**
```bash
php artisan make:migration create_plate_detections_table
# Copy content from laravel_example/create_plate_detections_table.php
php artisan migrate
```

4. **Configure Flask to send to Laravel:**

In `.env`:
```bash
LARAVEL_WEBHOOK_URL=http://your-laravel-app.com/api/alpr/webhook
```

5. **Test it:**
```bash
curl -X POST http://localhost:5000/api/v1/detect \
  -F "file=@image.jpg" \
  -F "send_laravel=true"
```

📖 **Full Laravel integration guide:** See `laravel_example/LARAVEL_INTEGRATION.md`

## 📚 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/api/v1/detect` | POST | Single image detection |
| `/api/v1/detect/batch` | POST | Batch image detection |
| `/api/v1/detect/video` | POST | Video processing |
| `/api/v1/results/{id}` | GET | Retrieve saved results |

📖 **Full API documentation:** See `API_README.md`

## 🧪 Testing

Run the test suite:

```bash
# Make sure server is running first
python start_api.py

# In another terminal
python test_api.py
```

## 📂 Response Examples

### JSON Response

```json
{
  "result_id": "550e8400-e29b-41d4-a716-446655440000",
  "timestamp": "2026-01-23T10:30:00",
  "source_image": "image.jpg",
  "total_detections": 2,
  "detections": [
    {
      "plate_text": "ABC1234",
      "confidence": 0.9235,
      "bbox": {
        "x1": 120.5,
        "y1": 340.2,
        "x2": 420.8,
        "y2": 390.5
      },
      "timestamp": "2026-01-23T10:30:00",
      "image_path": "image.jpg"
    }
  ],
  "saved_locally": true,
  "local_file": "results/550e8400_20260123_103000.json"
}
```

### CSV Response

```csv
result_id,timestamp,plate_text,confidence,bbox_x1,bbox_y1,bbox_x2,bbox_y2,source_image
550e8400,2026-01-23T10:30:00,ABC1234,0.9235,120.5,340.2,420.8,390.5,image.jpg
```

## ⚙️ Configuration Options

All settings can be configured via environment variables or `.env` file:

```bash
# Model
MODEL_PATH=best.pt              # Path to YOLOv8 model
DEVICE=cuda                     # 'cuda', 'cpu', or empty for auto

# Detection
CONF_THRESHOLD=0.25             # Confidence threshold
IOU_THRESHOLD=0.7               # IoU threshold for NMS

# Server
FLASK_HOST=0.0.0.0              # Host to bind to
FLASK_PORT=5000                 # Port to bind to
FLASK_DEBUG=False               # Debug mode

# Directories
UPLOAD_FOLDER=uploads           # Uploaded files
RESULTS_FOLDER=results          # Saved results
OUTPUT_FOLDER=outputs           # Annotated outputs

# Laravel Integration
LARAVEL_WEBHOOK_URL=            # Laravel webhook endpoint
LARAVEL_TIMEOUT=30              # Request timeout in seconds
```

## 🐛 Troubleshooting

### "Model file not found"
- Place your `best.pt` model in the project root
- Or set `MODEL_PATH` in `.env`

### "CUDA out of memory"
- Set `DEVICE=cpu` in `.env`
- Or reduce image size

### "Module not found"
```bash
pip install -r requirements.txt
```

### Laravel webhook not working
- Check `LARAVEL_WEBHOOK_URL` is correct
- Verify Laravel endpoint is accessible
- Check Laravel logs: `tail -f storage/logs/laravel.log`

## 📖 Documentation

- **API_README.md** - Complete API documentation
- **laravel_example/LARAVEL_INTEGRATION.md** - Laravel integration guide
- **.env.example** - Configuration template

## 🚀 Production Deployment

### Using Gunicorn

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Using Docker

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p uploads results outputs logs
EXPOSE 5000
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app:app"]
```

Build and run:
```bash
docker build -t alpr-api .
docker run -p 5000:5000 -v $(pwd)/best.pt:/app/best.pt alpr-api
```

## 📊 What's Different from Original

| Feature | Original | Flask API |
|---------|----------|-----------|
| Interface | Command-line | REST API |
| Output | Terminal + files | JSON/CSV + files |
| Integration | Manual | Webhook to Laravel |
| Batch Processing | Manual script | Single API call |
| Access | Local only | Network accessible |
| Testing | Manual | Automated tests |

## 💡 Next Steps

1. ✅ Install dependencies and start server
2. ✅ Test with sample images
3. ✅ Configure Laravel integration (if needed)
4. ✅ Deploy to production
5. ✅ Monitor logs and results

## 📞 Support

- Check logs in `logs/app.log`
- Review API documentation in `API_README.md`
- Test endpoints with `test_api.py`

---

**Ready to detect license plates! 🚗💨**
