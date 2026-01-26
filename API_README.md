# Flask API for License Plate Detection & Recognition

REST API service for automatic license plate detection and recognition using YOLOv8 and EasyOCR.

## Features

- 🚗 **Single Image Detection** - Process individual images
- 📦 **Batch Processing** - Handle multiple images at once
- 🎥 **Video Processing** - Detect plates in video files
- 📊 **Flexible Output** - Results in JSON or CSV format
- 💾 **Local Storage** - Save results for testing and audit
- 🔗 **Laravel Integration** - Send results to Laravel via webhooks
- ⚡ **GPU/CPU Support** - Automatic device detection
- 🌐 **CORS Enabled** - Ready for cross-origin requests

## Quick Start

### 1. Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Create a `.env` file or set environment variables:

```bash
# Model settings
MODEL_PATH=best.pt
DEVICE=cuda  # or cpu, or leave empty for auto-detect

# Detection thresholds
CONF_THRESHOLD=0.25
IOU_THRESHOLD=0.7

# Directories
UPLOAD_FOLDER=uploads
RESULTS_FOLDER=results
OUTPUT_FOLDER=outputs

# Laravel integration
LARAVEL_WEBHOOK_URL=http://your-laravel-app.com/api/alpr/webhook
LARAVEL_TIMEOUT=30

# Server settings
FLASK_HOST=0.0.0.0
FLASK_PORT=5000
FLASK_DEBUG=False
```

### 3. Run the Server

```bash
python app.py
```

The API will be available at `http://localhost:5000`

## API Endpoints

### Health Check

```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "service": "ALPR API",
  "version": "1.0.0",
  "timestamp": "2026-01-23T10:30:00",
  "model_loaded": true,
  "device": "cuda"
}
```

### Single Image Detection

```http
POST /api/v1/detect
Content-Type: multipart/form-data
```

**Parameters:**
- `file` (required) - Image file
- `format` (optional) - Response format: `json` (default) or `csv`
- `save_local` (optional) - Save to local storage: `true` (default) or `false`
- `send_laravel` (optional) - Send to Laravel: `true` or `false` (default)
- `save_image` (optional) - Save annotated image: `true` (default) or `false`

**Example using cURL:**
```bash
curl -X POST http://localhost:5000/api/v1/detect \
  -F "file=@/path/to/image.jpg" \
  -F "format=json" \
  -F "save_local=true" \
  -F "send_laravel=false"
```

**Example using Python:**
```python
import requests

url = "http://localhost:5000/api/v1/detect"
files = {'file': open('image.jpg', 'rb')}
data = {
    'format': 'json',
    'save_local': 'true',
    'send_laravel': 'false'
}

response = requests.post(url, files=files, data=data)
print(response.json())
```

**JSON Response:**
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
      "raw_text": "ABC-1234",
      "timestamp": "2026-01-23T10:30:00.123456",
      "image_path": "image.jpg",
      "frame_number": null
    }
  ],
  "saved_locally": true,
  "local_file": "results/550e8400_20260123_103000.json",
  "sent_to_laravel": false
}
```

**CSV Response:**
```csv
result_id,timestamp,plate_text,confidence,bbox_x1,bbox_y1,bbox_x2,bbox_y2,source_image
550e8400-e29b-41d4-a716-446655440000,2026-01-23T10:30:00,ABC1234,0.9235,120.5,340.2,420.8,390.5,image.jpg
```

### Batch Image Detection

```http
POST /api/v1/detect/batch
Content-Type: multipart/form-data
```

**Parameters:**
- `files[]` (required) - Multiple image files
- `format` (optional) - Response format: `json` (default) or `csv`
- `save_local` (optional) - Save to local storage: `true` (default) or `false`
- `send_laravel` (optional) - Send to Laravel: `true` or `false` (default)

**Example using cURL:**
```bash
curl -X POST http://localhost:5000/api/v1/detect/batch \
  -F "files[]=@image1.jpg" \
  -F "files[]=@image2.jpg" \
  -F "files[]=@image3.jpg" \
  -F "format=json"
```

**Example using Python:**
```python
import requests

url = "http://localhost:5000/api/v1/detect/batch"
files = [
    ('files[]', open('image1.jpg', 'rb')),
    ('files[]', open('image2.jpg', 'rb')),
    ('files[]', open('image3.jpg', 'rb'))
]
data = {'format': 'json'}

response = requests.post(url, files=files, data=data)
print(response.json())
```

### Video Processing

```http
POST /api/v1/detect/video
Content-Type: multipart/form-data
```

**Parameters:**
- `file` (required) - Video file
- `format` (optional) - Response format: `json` (default) or `csv`
- `save_local` (optional) - Save to local storage: `true` (default) or `false`
- `send_laravel` (optional) - Send to Laravel: `true` or `false` (default)
- `skip_frames` (optional) - Process every Nth frame: integer (default 1)

**Example using cURL:**
```bash
curl -X POST http://localhost:5000/api/v1/detect/video \
  -F "file=@video.mp4" \
  -F "format=json" \
  -F "skip_frames=5"
```

**Example using Python:**
```python
import requests

url = "http://localhost:5000/api/v1/detect/video"
files = {'file': open('video.mp4', 'rb')}
data = {
    'format': 'json',
    'skip_frames': '5'  # Process every 5th frame
}

response = requests.post(url, files=files, data=data)
print(response.json())
```

### Retrieve Saved Results

```http
GET /api/v1/results/{result_id}?format=json
```

**Parameters:**
- `result_id` (path, required) - UUID of the result set
- `format` (query, optional) - Response format: `json` or `csv`

**Example:**
```bash
curl http://localhost:5000/api/v1/results/550e8400-e29b-41d4-a716-446655440000?format=json
```

## Laravel Integration

### Setting up the Webhook

In your Laravel application, create a route and controller to receive ALPR results:

**routes/api.php:**
```php
Route::post('/alpr/webhook', [AlprController::class, 'webhook']);
```

**app/Http/Controllers/AlprController.php:**
```php
<?php

namespace App\Http\Controllers;

use Illuminate\Http\Request;
use Illuminate\Support\Facades\Log;

class AlprController extends Controller
{
    public function webhook(Request $request)
    {
        // Validate incoming data
        $validated = $request->validate([
            'timestamp' => 'required|string',
            'total_detections' => 'required|integer',
            'detections' => 'required|array',
            'detections.*.plate_text' => 'required|string',
            'detections.*.confidence' => 'required|numeric',
            'detections.*.bbox' => 'nullable|array',
        ]);
        
        // Process detections
        foreach ($validated['detections'] as $detection) {
            // Save to database
            \App\Models\PlateDetection::create([
                'plate_number' => $detection['plate_text'],
                'confidence' => $detection['confidence'],
                'bbox_x1' => $detection['bbox']['x1'] ?? null,
                'bbox_y1' => $detection['bbox']['y1'] ?? null,
                'bbox_x2' => $detection['bbox']['x2'] ?? null,
                'bbox_y2' => $detection['bbox']['y2'] ?? null,
                'detected_at' => now(),
            ]);
        }
        
        Log::info('Received ALPR webhook', [
            'total_detections' => $validated['total_detections']
        ]);
        
        return response()->json([
            'success' => true,
            'message' => 'Detections received'
        ], 200);
    }
}
```

**Migration:**
```bash
php artisan make:migration create_plate_detections_table
```

```php
<?php

use Illuminate\Database\Migrations\Migration;
use Illuminate\Database\Schema\Blueprint;
use Illuminate\Support\Facades\Schema;

return new class extends Migration
{
    public function up()
    {
        Schema::create('plate_detections', function (Blueprint $table) {
            $table->id();
            $table->string('plate_number');
            $table->decimal('confidence', 5, 4);
            $table->decimal('bbox_x1', 10, 2)->nullable();
            $table->decimal('bbox_y1', 10, 2)->nullable();
            $table->decimal('bbox_x2', 10, 2)->nullable();
            $table->decimal('bbox_y2', 10, 2)->nullable();
            $table->timestamp('detected_at');
            $table->timestamps();
        });
    }

    public function down()
    {
        Schema::dropIfExists('plate_detections');
    }
};
```

### Sending from Flask to Laravel

Configure the webhook URL in your `.env` file:

```bash
LARAVEL_WEBHOOK_URL=http://your-laravel-app.com/api/alpr/webhook
```

Then use the API with `send_laravel=true`:

```bash
curl -X POST http://localhost:5000/api/v1/detect \
  -F "file=@image.jpg" \
  -F "send_laravel=true"
```

## Testing

### Using Postman

1. Create a new POST request to `http://localhost:5000/api/v1/detect`
2. Go to "Body" → "form-data"
3. Add key `file` with type "File" and select an image
4. Add key `format` with value `json`
5. Click "Send"

### Using Python Script

Create a test script `test_api.py`:

```python
import requests
from pathlib import Path

API_URL = "http://localhost:5000"

def test_single_image():
    """Test single image detection."""
    url = f"{API_URL}/api/v1/detect"
    
    with open('test_image.jpg', 'rb') as f:
        files = {'file': f}
        data = {
            'format': 'json',
            'save_local': 'true',
            'save_image': 'true'
        }
        
        response = requests.post(url, files=files, data=data)
        
    print("Status Code:", response.status_code)
    print("Response:", response.json())

def test_batch():
    """Test batch processing."""
    url = f"{API_URL}/api/v1/detect/batch"
    
    files = [
        ('files[]', open('image1.jpg', 'rb')),
        ('files[]', open('image2.jpg', 'rb'))
    ]
    data = {'format': 'json'}
    
    response = requests.post(url, files=files, data=data)
    
    print("Status Code:", response.status_code)
    print("Response:", response.json())

if __name__ == '__main__':
    test_single_image()
    # test_batch()
```

## Directory Structure

```
.
├── app.py                 # Main Flask application
├── alpr_service.py        # ALPR service module
├── config.py              # Configuration settings
├── requirements.txt       # Python dependencies
├── best.pt               # YOLOv8 model weights
├── uploads/              # Uploaded files (created automatically)
├── results/              # Saved results (created automatically)
├── outputs/              # Annotated images/videos (created automatically)
└── logs/                 # Application logs (created automatically)
```

## Deployment

### Production Deployment with Gunicorn

1. Install Gunicorn:
```bash
pip install gunicorn
```

2. Run with Gunicorn:
```bash
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Using Docker

Create `Dockerfile`:

```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Create directories
RUN mkdir -p uploads results outputs logs

# Expose port
EXPOSE 5000

# Run application
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app:app"]
```

Build and run:
```bash
docker build -t alpr-api .
docker run -p 5000:5000 -v $(pwd)/best.pt:/app/best.pt alpr-api
```

## Troubleshooting

### Model not found
- Ensure `best.pt` is in the project root or set `MODEL_PATH` environment variable
- Check file permissions

### CUDA out of memory
- Set `DEVICE=cpu` in environment variables
- Reduce batch size or image resolution

### OCR not working
- Ensure EasyOCR is properly installed: `pip install easyocr`
- Check if model files are downloaded (first run downloads models)

### Laravel webhook failing
- Verify `LARAVEL_WEBHOOK_URL` is correct
- Check Laravel logs for incoming request errors
- Ensure CORS is configured properly in Laravel

## License

GPL-3.0 License

## Support

For issues and questions, please check the main project documentation.
