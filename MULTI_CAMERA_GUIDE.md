# Multi-Camera Setup Guide: Differentiate Entry and Exit Gates

This guide shows you how to set up multiple cameras for different gates (entrance/exit) and track which gate detected which vehicle.

---

## Database Migration with Gate Support

The updated migration includes fields to differentiate between cameras and gates:

```php
<?php
// database/migrations/2026_01_25_000000_create_plate_detections_table.php

use Illuminate\Database\Migrations\Migration;
use Illuminate\Database\Schema\Blueprint;
use Illuminate\Support\Facades\Schema;

return new class extends Migration
{
    public function up(): void
    {
        Schema::create('plate_detections', function (Blueprint $table) {
            $table->id();
            
            // Plate information
            $table->string('plate_number', 20)->index();
            $table->decimal('confidence', 5, 4);
            
            // Bounding box coordinates
            $table->decimal('bbox_x1', 10, 2)->nullable();
            $table->decimal('bbox_y1', 10, 2)->nullable();
            $table->decimal('bbox_x2', 10, 2)->nullable();
            $table->decimal('bbox_y2', 10, 2)->nullable();
            
            // Source information
            $table->string('image_path')->nullable();
            $table->integer('frame_number')->nullable();
            
            // Gate/Camera identification - NEW FIELDS
            $table->string('camera_id', 50)->nullable()->index();
            $table->string('gate_type', 20)->nullable()->index(); // 'entrance', 'exit', etc.
            $table->string('location', 100)->nullable(); // Optional: gate location/name
            
            // Detection timestamp
            $table->timestamp('detected_at');
            
            // Store raw JSON data from API
            $table->json('raw_data')->nullable();
            
            $table->timestamps();
            
            // Indexes for common queries
            $table->index('detected_at');
            $table->index(['plate_number', 'detected_at']);
            $table->index(['gate_type', 'detected_at']);
            $table->index(['camera_id', 'detected_at']);
        });
    }

    public function down(): void
    {
        Schema::dropIfExists('plate_detections');
    }
};
```

---

## Running Multiple Camera Instances

### Scenario: 2 Cameras (Entrance + Exit)

#### Terminal 1: Flask API Server
```powershell
python start_api.py
# Running on http://localhost:5000
```

#### Terminal 2: Entrance Camera (Camera 0)
```powershell
python run_webcam_detection.py `
  --camera 0 `
  --gate-type entrance `
  --location "Main Gate - North Entrance" `
  --save-frames `
  --confidence 0.75
```

#### Terminal 3: Exit Camera (Camera 1)
```powershell
python run_webcam_detection.py `
  --camera 1 `
  --gate-type exit `
  --location "Main Gate - South Exit" `
  --save-frames `
  --confidence 0.75
```

#### Terminal 4: Laravel Application
```bash
# In your Laravel project directory
php artisan serve
```

---

## Command Line Options Explained

### Webcam Detection Options

```powershell
python run_webcam_detection.py [OPTIONS]
```

**Gate Identification (NEW):**
- `--gate-type`, `-g` - Gate type: `entrance`, `exit`, `parking`, etc.
- `--location`, `-l` - Location/name: "Main Gate - North", "Building A", etc.
- `--camera`, `-c` - Camera ID: 0, 1, 2, etc. (default: 0)

**Detection Settings:**
- `--flask-url`, `-f` - Flask API URL (default: http://localhost:5000)
- `--interval`, `-i` - Seconds between detections (default: 1.0)
- `--cooldown` - Duplicate cooldown in seconds (default: 30.0)
- `--confidence` - Minimum confidence threshold (default: 0.7)

**Output Options:**
- `--save-frames` - Save frames with detections
- `--output-dir`, `-o` - Directory for saved frames (default: webcam_captures)
- `--show` - Show preview window (default: enabled)
- `--no-show` - Disable preview window

**Laravel Integration:**
- Enabled by default
- `--no-laravel` - Disable sending to Laravel

---

## Real-World Examples

### Example 1: Parking Lot with 3 Gates

```powershell
# Terminal 1: API Server
python start_api.py

# Terminal 2: North Entrance
python run_webcam_detection.py --camera 0 --gate-type entrance --location "North Gate"

# Terminal 3: South Entrance
python run_webcam_detection.py --camera 1 --gate-type entrance --location "South Gate"

# Terminal 4: Exit Gate
python run_webcam_detection.py --camera 2 --gate-type exit --location "Main Exit"
```

### Example 2: Building with Entry/Exit on Different Floors

```powershell
# Ground Floor Entrance
python run_webcam_detection.py `
  --camera 0 `
  --gate-type entrance `
  --location "Ground Floor - Main Lobby"

# Basement Exit
python run_webcam_detection.py `
  --camera 1 `
  --gate-type exit `
  --location "Basement - Parking Exit"
```

### Example 3: Multiple Buildings

```powershell
# Building A - Entrance
python run_webcam_detection.py --camera 0 --gate-type entrance --location "Building A"

# Building B - Entrance  
python run_webcam_detection.py --camera 1 --gate-type entrance --location "Building B"

# Shared Exit
python run_webcam_detection.py --camera 2 --gate-type exit --location "Common Exit"
```

---

## Laravel Integration Examples

### New Laravel API Endpoints

The updated controller now supports:

```php
// Get all entrance detections
GET /api/alpr/gate/entrance

// Get all exit detections
GET /api/alpr/gate/exit

// Search plates at specific gate
GET /api/alpr/search?plate=ABC1234&gate_type=entrance

// Search by camera
GET /api/alpr/search?plate=ABC1234&camera_id=0

// Match entrance and exit for a plate
GET /api/alpr/match/ABC1234
```

### Query Examples

**Get entrance detections:**
```powershell
curl http://localhost:8000/api/alpr/gate/entrance
```

**Search for a specific plate at entrance:**
```powershell
curl "http://localhost:8000/api/alpr/search?plate=ABC1234&gate_type=entrance"
```

**Match entry and exit for a vehicle:**
```powershell
curl http://localhost:8000/api/alpr/match/ABC1234
```

Response:
```json
{
  "success": true,
  "plate_number": "ABC1234",
  "entrance": {
    "id": 1,
    "plate_number": "ABC1234",
    "confidence": 0.92,
    "gate_type": "entrance",
    "camera_id": "0",
    "location": "Main Gate - North Entrance",
    "detected_at": "2026-01-25T10:30:00"
  },
  "exit": {
    "id": 45,
    "plate_number": "ABC1234",
    "confidence": 0.88,
    "gate_type": "exit",
    "camera_id": "1",
    "location": "Main Gate - South Exit",
    "detected_at": "2026-01-25T12:15:00"
  },
  "duration_minutes": 105
}
```

---

## Laravel Model Scopes

Use these in your Laravel code:

```php
use App\Models\PlateDetection;

// Get all entrance detections
$entrances = PlateDetection::entrance()->get();

// Get all exit detections
$exits = PlateDetection::exit()->get();

// Get detections by specific gate type
$parkingDetections = PlateDetection::byGateType('parking')->get();

// Get detections from specific camera
$camera0Detections = PlateDetection::byCameraId('0')->get();

// Find vehicles still in the building (entered but not exited)
$entered = PlateDetection::entrance()
    ->where('detected_at', '>=', now()->subHours(24))
    ->pluck('plate_number')
    ->unique();

$exited = PlateDetection::exit()
    ->where('detected_at', '>=', now()->subHours(24))
    ->pluck('plate_number')
    ->unique();

$stillInside = $entered->diff($exited);

// Calculate average parking duration
$plates = PlateDetection::select('plate_number')
    ->groupBy('plate_number')
    ->get();

foreach ($plates as $plateGroup) {
    $entrance = PlateDetection::where('plate_number', $plateGroup->plate_number)
        ->entrance()
        ->latest('detected_at')
        ->first();
    
    $exit = PlateDetection::where('plate_number', $plateGroup->plate_number)
        ->exit()
        ->latest('detected_at')
        ->first();
    
    if ($entrance && $exit) {
        $duration = $entrance->detected_at->diffInMinutes($exit->detected_at);
        echo "{$plateGroup->plate_number}: {$duration} minutes\n";
    }
}
```

---

## Testing Video Files with Gate Information

You can also process video files with gate information:

```powershell
# Process entrance video
curl -X POST http://localhost:5000/api/v1/detect/video `
  -F "file=@entrance_footage.mp4" `
  -F "send_laravel=true" `
  -F "camera_id=0" `
  -F "gate_type=entrance" `
  -F "location=North Gate"

# Process exit video
curl -X POST http://localhost:5000/api/v1/detect/video `
  -F "file=@exit_footage.mp4" `
  -F "send_laravel=true" `
  -F "camera_id=1" `
  -F "gate_type=exit" `
  -F "location=South Exit"
```

---

## Using Batch Detection with Gates

Process multiple images from one gate:

```powershell
curl -X POST http://localhost:5000/api/v1/detect/batch `
  -F "files[]=@entrance1.jpg" `
  -F "files[]=@entrance2.jpg" `
  -F "files[]=@entrance3.jpg" `
  -F "send_laravel=true" `
  -F "camera_id=0" `
  -F "gate_type=entrance" `
  -F "location=Main Entrance"
```

---

## Network Camera Setup (IP Cameras)

If you're using IP cameras instead of USB webcams, modify the camera source:

```python
# Edit run_webcam_detection.py or create a custom script
# Replace:
# self.cap = cv2.VideoCapture(self.config.camera_id)

# With RTSP stream:
rtsp_url = "rtsp://username:password@192.168.1.100:554/stream1"
self.cap = cv2.VideoCapture(rtsp_url)
```

Example for IP cameras:

```powershell
# Entrance IP Camera
python run_webcam_detection.py `
  --camera "rtsp://admin:pass@192.168.1.100:554/stream1" `
  --gate-type entrance `
  --location "North Gate"

# Exit IP Camera
python run_webcam_detection.py `
  --camera "rtsp://admin:pass@192.168.1.101:554/stream1" `
  --gate-type exit `
  --location "South Exit"
```

---

## Systemd Service for Linux (Production)

Create service files for each camera:

**`/etc/systemd/system/alpr-entrance.service`**
```ini
[Unit]
Description=ALPR Entrance Camera
After=network.target

[Service]
Type=simple
User=alpr
WorkingDirectory=/opt/alpr
Environment="PATH=/opt/alpr/.venv/bin"
ExecStart=/opt/alpr/.venv/bin/python run_webcam_detection.py --camera 0 --gate-type entrance --location "Main Entrance"
Restart=always

[Install]
WantedBy=multi-user.target
```

**`/etc/systemd/system/alpr-exit.service`**
```ini
[Unit]
Description=ALPR Exit Camera
After=network.target

[Service]
Type=simple
User=alpr
WorkingDirectory=/opt/alpr
Environment="PATH=/opt/alpr/.venv/bin"
ExecStart=/opt/alpr/.venv/bin/python run_webcam_detection.py --camera 1 --gate-type exit --location "Main Exit"
Restart=always

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl enable alpr-entrance alpr-exit
sudo systemctl start alpr-entrance alpr-exit
sudo systemctl status alpr-entrance alpr-exit
```

---

## Windows Service Alternative

Use NSSM (Non-Sucking Service Manager):

```powershell
# Download NSSM from https://nssm.cc/download

# Install entrance camera service
nssm install ALPR-Entrance "D:\path\to\.venv\Scripts\python.exe"
nssm set ALPR-Entrance AppDirectory "D:\path\to\project"
nssm set ALPR-Entrance AppParameters "run_webcam_detection.py --camera 0 --gate-type entrance --location ""Main Entrance"""
nssm start ALPR-Entrance

# Install exit camera service
nssm install ALPR-Exit "D:\path\to\.venv\Scripts\python.exe"
nssm set ALPR-Exit AppDirectory "D:\path\to\project"
nssm set ALPR-Exit AppParameters "run_webcam_detection.py --camera 1 --gate-type exit --location ""Main Exit"""
nssm start ALPR-Exit
```

---

## Monitoring and Logs

### Check Webcam Detection Logs

Each instance will log to console:
- Plates detected with gate information
- API communication status
- Laravel webhook success/failure

### Check Laravel Logs

```bash
tail -f storage/logs/laravel.log
```

### Check Flask API Logs

```bash
tail -f logs/app.log
```

### Query Recent Detections

```php
// Laravel Tinker
php artisan tinker

// Last 10 entrance detections
PlateDetection::entrance()->latest()->take(10)->get();

// Last 10 exit detections
PlateDetection::exit()->latest()->take(10)->get();

// Detections from last hour
PlateDetection::where('detected_at', '>=', now()->subHour())->get();
```

---

## Troubleshooting

### Multiple cameras not working

1. **Check camera IDs:**
   ```powershell
   # Test each camera
   python -c "import cv2; print([cv2.VideoCapture(i).isOpened() for i in range(5)])"
   ```

2. **Use different USB ports** - Some USB hubs don't support multiple cameras

3. **Check bandwidth** - Lower resolution if needed:
   ```powershell
   python run_webcam_detection.py --camera 0 --width 640 --height 480
   ```

### Laravel not receiving gate information

1. **Check webhook payload:**
   - View Laravel logs for incoming data
   - Verify `camera_id`, `gate_type`, `location` fields

2. **Test manually:**
   ```powershell
   curl -X POST http://localhost:8000/api/alpr/webhook `
     -H "Content-Type: application/json" `
     -d '{
       "timestamp":"2026-01-25T10:00:00",
       "total_detections":1,
       "camera_id":"0",
       "gate_type":"entrance",
       "location":"Test Gate",
       "detections":[{
         "plate_text":"TEST123",
         "confidence":0.95,
         "bbox":{"x1":100,"y1":200,"x2":300,"y2":250}
       }]
     }'
   ```

### Same plate detected at both gates simultaneously

This is expected if the vehicle is at the boundary. Use the `detected_at` timestamp and `camera_id` to determine the actual gate.

---

## Summary

### Key Features:
✅ **camera_id** - Identifies which physical camera detected the plate  
✅ **gate_type** - Categorizes as entrance, exit, parking, etc.  
✅ **location** - Human-readable gate name/location  
✅ **Match endpoint** - Automatically pairs entrance/exit for duration calculation  
✅ **Scopes** - Easy querying by gate type or camera in Laravel  

### Database Fields Added:
- `camera_id` - Camera identifier
- `gate_type` - Gate category  
- `location` - Gate location/name

### Command Line Usage:
```powershell
python run_webcam_detection.py --camera 0 --gate-type entrance --location "Main Gate"
```

### Laravel Queries:
```php
PlateDetection::entrance()->get();
PlateDetection::exit()->get();
PlateDetection::byCameraId('0')->get();
```

This setup allows you to track vehicles across multiple entry/exit points with full traceability!
