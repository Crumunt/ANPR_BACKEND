"""
Unified Data Models for ALPR System

Provides consistent data structures across the entire application.
Replaces the fragmented ALPRResult and PlateResult classes.

Author: GitHub Copilot (Refactored)
License: GPL-3.0
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import List, Optional, Dict, Any
import numpy as np


@dataclass
class BoundingBox:
    """Bounding box coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float
    
    def to_list(self) -> List[float]:
        """Convert to [x1, y1, x2, y2] list."""
        return [self.x1, self.y1, self.x2, self.y2]
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            'x1': round(self.x1, 2),
            'y1': round(self.y1, 2),
            'x2': round(self.x2, 2),
            'y2': round(self.y2, 2)
        }
    
    @classmethod
    def from_list(cls, coords: List[float]) -> 'BoundingBox':
        """Create from [x1, y1, x2, y2] list."""
        return cls(x1=coords[0], y1=coords[1], x2=coords[2], y2=coords[3])
    
    @classmethod
    def from_numpy(cls, coords: np.ndarray) -> 'BoundingBox':
        """Create from numpy array."""
        return cls(x1=float(coords[0]), y1=float(coords[1]), 
                  x2=float(coords[2]), y2=float(coords[3]))


@dataclass
class PlateDetection:
    """
    Unified license plate detection result.
    
    Replaces both ALPRResult and PlateResult with a single consistent model.
    Includes all features from both temporal voting pipeline and basic detection.
    
    Attributes:
        plate_text: Final recognized plate text
        confidence: Overall confidence score (0.0-1.0)
        bbox: Bounding box coordinates (smoothed if from pipeline)
        raw_bbox: Original detection bounding box (before smoothing)
        raw_text: Raw OCR output before post-processing
        timestamp: Detection timestamp
        source_path: Path to source image/video
        frame_number: Frame number (for video sources)
        track_id: Tracking ID (from ALPR pipeline)
        is_finalized: Whether consensus was reached (temporal voting)
        format_name: Matched plate format (e.g., "PH_ABC-1234")
        voting_stats: Statistics from temporal voting
        request_id: Request identifier for tracing
    """
    plate_text: str
    confidence: float
    bbox: BoundingBox
    raw_bbox: Optional[BoundingBox] = None
    raw_text: Optional[str] = None
    timestamp: Optional[datetime] = None
    source_path: Optional[str] = None
    frame_number: Optional[int] = None
    track_id: Optional[int] = None
    is_finalized: bool = False
    format_name: Optional[str] = None
    voting_stats: Dict[str, Any] = field(default_factory=dict)
    request_id: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to dictionary for JSON serialization.
        
        Returns:
            Dictionary representation with all fields.
        """
        return {
            'plate_text': self.plate_text,
            'confidence': round(self.confidence, 4) if self.confidence else None,
            'bbox': self.bbox.to_dict(),
            'raw_bbox': self.raw_bbox.to_dict() if self.raw_bbox else None,
            'raw_text': self.raw_text,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            'source_path': self.source_path,
            'frame_number': self.frame_number,
            'track_id': self.track_id,
            'is_finalized': self.is_finalized,
            'format_name': self.format_name,
            'voting_stats': self.voting_stats,
            'request_id': self.request_id
        }
    
    @classmethod
    def from_pipeline_result(cls, result, request_id: Optional[str] = None, 
                            source_path: Optional[str] = None) -> 'PlateDetection':
        """
        Create from ALPR pipeline PlateResult.
        
        Args:
            result: PlateResult from ultralytics.yolo.v8.detect.alpr_pipeline
            request_id: Optional request identifier
            source_path: Optional source file path
        
        Returns:
            PlateDetection instance
        """
        return cls(
            plate_text=result.plate_text,
            confidence=float(result.confidence),
            bbox=BoundingBox.from_numpy(result.bbox),
            raw_bbox=BoundingBox.from_numpy(result.raw_bbox),
            raw_text=result.ocr_raw,
            timestamp=datetime.now(),
            source_path=source_path,
            frame_number=result.frame_id,
            track_id=result.track_id,
            is_finalized=result.is_finalized,
            format_name=result.format_name,
            voting_stats=result.voting_stats,
            request_id=request_id
        )


@dataclass
class DetectionRequest:
    """Request metadata for tracking and logging."""
    request_id: str
    source_type: str  # 'image', 'video', 'batch'
    source_path: str
    timestamp: datetime = field(default_factory=datetime.now)
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectionResponse:
    """Complete detection response with metadata."""
    request_id: str
    timestamp: datetime
    source_type: str
    total_detections: int
    unique_plates: int
    detections: List[PlateDetection]
    processing_time_ms: Optional[float] = None
    errors: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON response."""
        return {
            'request_id': self.request_id,
            'timestamp': self.timestamp.isoformat(),
            'source_type': self.source_type,
            'total_detections': self.total_detections,
            'unique_plates': self.unique_plates,
            'processing_time_ms': round(self.processing_time_ms, 2) if self.processing_time_ms else None,
            'detections': [d.to_dict() for d in self.detections],
            'errors': self.errors
        }
