"""
Laravel Routes for ALPR API Integration

Add these routes to routes/api.php:
"""

<?php

use App\Http\Controllers\AlprController;
use Illuminate\Support\Facades\Route;

// ALPR API Routes
Route::prefix('alpr')->group(function () {
    
    // Webhook endpoint (called by Flask API)
    Route::post('/webhook', [AlprController::class, 'webhook'])
        ->name('alpr.webhook');
    
    // View detections
    Route::get('/detections', [AlprController::class, 'index'])
        ->name('alpr.detections.index');
    
    // View single detection
    Route::get('/detections/{id}', [AlprController::class, 'show'])
        ->name('alpr.detections.show');
    
    // Search plates
    Route::get('/search', [AlprController::class, 'search'])
        ->name('alpr.search');
    
    // Get detections by gate type
    Route::get('/gate/{type}', [AlprController::class, 'byGate'])
        ->name('alpr.gate');
    
    // Match entrance/exit for a plate
    Route::get('/match/{plate}', [AlprController::class, 'matchPlate'])
        ->name('alpr.match');
});
