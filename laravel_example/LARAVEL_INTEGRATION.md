# Laravel Integration Guide

This guide shows you how to integrate the Flask ALPR API with your Laravel application.

## Quick Setup

### 1. Install Laravel Files

Copy the files from the `laravel_example` directory to your Laravel project:

```bash
# Controller
cp laravel_example/AlprController.php app/Http/Controllers/

# Model
cp laravel_example/PlateDetection.php app/Models/

# Migration
cp laravel_example/create_plate_detections_table.php database/migrations/2026_01_23_000000_create_plate_detections_table.php
```

### 2. Add Routes

Add the routes from `laravel_example/api_routes.php` to your `routes/api.php`:

```php
use App\Http\Controllers\AlprController;

Route::prefix('alpr')->group(function () {
    Route::post('/webhook', [AlprController::class, 'webhook']);
    Route::get('/detections', [AlprController::class, 'index']);
    Route::get('/detections/{id}', [AlprController::class, 'show']);
    Route::get('/search', [AlprController::class, 'search']);
});
```

### 3. Run Migrations

```bash
php artisan migrate
```

### 4. Configure Flask API

Update your Flask `.env` file with your Laravel webhook URL:

```bash
LARAVEL_WEBHOOK_URL=http://your-laravel-app.com/api/alpr/webhook
```

## Testing the Integration

### Test the Webhook Endpoint

```bash
curl -X POST http://your-laravel-app.com/api/alpr/webhook \
  -H "Content-Type: application/json" \
  -d '{
    "timestamp": "2026-01-23T10:30:00",
    "total_detections": 1,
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
        "image_path": "test.jpg"
      }
    ]
  }'
```

### Send from Flask API

```bash
curl -X POST http://localhost:5000/api/v1/detect \
  -F "file=@test_image.jpg" \
  -F "send_laravel=true"
```

## API Endpoints

### Webhook (Receive from Flask)

```
POST /api/alpr/webhook
```

**Request Body:**
```json
{
  "timestamp": "2026-01-23T10:30:00",
  "total_detections": 1,
  "detections": [
    {
      "plate_text": "ABC1234",
      "confidence": 0.9235,
      "bbox": {
        "x1": 120.5,
        "y1": 340.2,
        "x2": 420.8,
        "y2": 390.5
      }
    }
  ]
}
```

### Get All Detections

```
GET /api/alpr/detections?per_page=15
```

**Response:**
```json
{
  "current_page": 1,
  "data": [
    {
      "id": 1,
      "plate_number": "ABC1234",
      "confidence": 0.9235,
      "bbox_x1": 120.5,
      "bbox_y1": 340.2,
      "bbox_x2": 420.8,
      "bbox_y2": 390.5,
      "detected_at": "2026-01-23T10:30:00",
      "created_at": "2026-01-23T10:30:01",
      "updated_at": "2026-01-23T10:30:01"
    }
  ],
  "per_page": 15,
  "total": 100
}
```

### Get Single Detection

```
GET /api/alpr/detections/{id}
```

### Search Plates

```
GET /api/alpr/search?plate=ABC
```

**Response:**
```json
{
  "success": true,
  "plate_number": "ABC",
  "total_found": 5,
  "detections": [...]
}
```

## Database Schema

The `plate_detections` table has the following structure:

| Column | Type | Description |
|--------|------|-------------|
| id | bigint | Primary key |
| plate_number | string(20) | Detected plate number |
| confidence | decimal(5,4) | OCR confidence (0-1) |
| bbox_x1 | decimal(10,2) | Bounding box X1 |
| bbox_y1 | decimal(10,2) | Bounding box Y1 |
| bbox_x2 | decimal(10,2) | Bounding box X2 |
| bbox_y2 | decimal(10,2) | Bounding box Y2 |
| image_path | string | Source image path |
| frame_number | integer | Video frame number |
| detected_at | timestamp | Detection timestamp |
| raw_data | json | Raw API response |
| created_at | timestamp | Record creation time |
| updated_at | timestamp | Record update time |

## Advanced Usage

### Custom Processing

Modify the `webhook()` method in `AlprController.php` to add custom logic:

```php
public function webhook(Request $request)
{
    $validated = $request->validate([...]);
    
    foreach ($validated['detections'] as $detection) {
        // Your custom logic here
        
        // Example: Send notification for specific plates
        if (in_array($detection['plate_text'], ['WANTED123', 'ALERT456'])) {
            Notification::send(
                User::where('role', 'security')->get(),
                new PlateAlertNotification($detection)
            );
        }
        
        // Example: Check against whitelist/blacklist
        $plateStatus = PlateRegistry::check($detection['plate_text']);
        
        // Save detection
        PlateDetection::create([...]);
    }
    
    return response()->json(['success' => true]);
}
```

### Event Broadcasting

Broadcast detections in real-time using Laravel Echo:

```php
use App\Events\PlateDetected;

public function webhook(Request $request)
{
    // ... validation ...
    
    foreach ($validated['detections'] as $detection) {
        $plateDetection = PlateDetection::create([...]);
        
        // Broadcast event
        broadcast(new PlateDetected($plateDetection));
    }
}
```

### Queue Processing

For high-volume scenarios, queue the webhook processing:

```php
use App\Jobs\ProcessPlateDetection;

public function webhook(Request $request)
{
    $validated = $request->validate([...]);
    
    // Queue the processing
    foreach ($validated['detections'] as $detection) {
        ProcessPlateDetection::dispatch($detection);
    }
    
    return response()->json([
        'success' => true,
        'message' => 'Detections queued for processing'
    ]);
}
```

## Security Considerations

### API Token Authentication

Add token-based authentication to the webhook:

```php
// In AlprController.php
public function webhook(Request $request)
{
    // Verify API token
    $token = $request->header('X-API-Token');
    if ($token !== config('services.alpr.api_token')) {
        return response()->json(['error' => 'Unauthorized'], 401);
    }
    
    // ... rest of code
}
```

Configure in Flask `app.py`:

```python
# In send_to_laravel function
headers = {
    'Content-Type': 'application/json',
    'X-API-Token': app.config.get('LARAVEL_API_TOKEN')
}
response = requests.post(url, json=payload, headers=headers)
```

### IP Whitelisting

Restrict webhook access to Flask server IP:

```php
// In AlprController.php or middleware
public function webhook(Request $request)
{
    $allowedIps = config('services.alpr.allowed_ips', []);
    
    if (!in_array($request->ip(), $allowedIps)) {
        return response()->json(['error' => 'Forbidden'], 403);
    }
    
    // ... rest of code
}
```

## Troubleshooting

### Webhook Not Receiving Data

1. Check Laravel logs: `tail -f storage/logs/laravel.log`
2. Verify route is registered: `php artisan route:list | grep alpr`
3. Test endpoint manually with curl
4. Check firewall settings

### Database Errors

1. Ensure migrations ran: `php artisan migrate:status`
2. Check database connection: `php artisan tinker` → `DB::connection()->getPdo()`
3. Verify column types match data being sent

### CORS Issues

If calling from frontend, add CORS middleware:

```bash
php artisan make:middleware AlprCorsMiddleware
```

```php
public function handle($request, Closure $next)
{
    return $next($request)
        ->header('Access-Control-Allow-Origin', '*')
        ->header('Access-Control-Allow-Methods', 'POST, GET, OPTIONS')
        ->header('Access-Control-Allow-Headers', 'Content-Type');
}
```

## Complete Integration Example

Here's a complete flow from image upload to Laravel database:

```python
# Python client sending image
import requests

# Send to Flask API
files = {'file': open('car.jpg', 'rb')}
data = {'send_laravel': 'true', 'format': 'json'}
response = requests.post('http://flask-api:5000/api/v1/detect', files=files, data=data)

print(response.json())
# Flask processes image → Sends to Laravel webhook → Saves to database
```

```bash
# Query results from Laravel
curl http://laravel-app/api/alpr/detections
```

```php
// In your Laravel view or API
$recentDetections = PlateDetection::latest('detected_at')
    ->limit(10)
    ->get();

foreach ($recentDetections as $detection) {
    echo "Plate: {$detection->plate_number} - Confidence: {$detection->confidence}\n";
}
```

## Support

For issues specific to Laravel integration, check:
- Laravel logs: `storage/logs/laravel.log`
- Database queries: Enable query logging in config/database.php
- API requests: Use tools like Laravel Telescope or Debugbar
