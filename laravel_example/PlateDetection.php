"""
Laravel Model for Plate Detection

Save this as: app/Models/PlateDetection.php
"""

<?php

namespace App\Models;

use Illuminate\Database\Eloquent\Factories\HasFactory;
use Illuminate\Database\Eloquent\Model;

class PlateDetection extends Model
{
    use HasFactory;

    /**
     * The table associated with the model.
     */
    protected $table = 'plate_detections';

    /**
     * The attributes that are mass assignable.
     */
    protected $fillable = [
        'plate_number',
        'confidence',
        'bbox_x1',
        'bbox_y1',
        'bbox_x2',
        'bbox_y2',
        'image_path',
        'frame_number',
        'camera_id',
        'gate_type',
        'location',
        'detected_at',
        'raw_data',
    ];

    /**
     * The attributes that should be cast.
     */
    protected $casts = [
        'confidence' => 'float',
        'bbox_x1' => 'float',
        'bbox_y1' => 'float',
        'bbox_x2' => 'float',
        'bbox_y2' => 'float',
        'frame_number' => 'integer',
        'detected_at' => 'datetime',
        'raw_data' => 'array',
    ];

    /**
     * Get the bounding box as an array.
     */
    public function getBboxAttribute()
    {
        return [
            'x1' => $this->bbox_x1,
            'y1' => $this->bbox_y1,
            'x2' => $this->bbox_x2,
            'y2' => $this->bbox_y2,
        ];
    }

    /**
     * Scope to filter by gate type
     */
    public function scopeByGateType($query, $gateType)
    {
        return $query->where('gate_type', $gateType);
    }

    /**
     * Scope to filter by camera
     */
    public function scopeByCameraId($query, $cameraId)
    {
        return $query->where('camera_id', $cameraId);
    }

    /**
     * Scope to get entrance detections
     */
    public function scopeEntrance($query)
    {
        return $query->where('gate_type', 'entrance');
    }

    /**
     * Scope to get exit detections
     */
    public function scopeExit($query)
    {
        return $query->where('gate_type', 'exit');
    }
}
