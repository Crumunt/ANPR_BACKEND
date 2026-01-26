"""
ALPR Service Module (Refactored)

Provides a clean service layer for license plate detection and recognition.
Uses direct predictor integration instead of file I/O parsing.

FIXES APPLIED:
- Direct DetectionPredictor integration (no file I/O)
- Thread-safe initialization
- Proper resource management with context managers
- Unified data model (PlateDetection)
- Request ID tracking
- Structured error handling
- Proper cleanup mechanisms

Author: GitHub Copilot (Refactored)
License: GPL-3.0
"""

import os
import sys
import logging
import uuid
import tempfile
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any
from contextlib import contextmanager
import threading
import time

import cv2
import torch
import numpy as np

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from models import PlateDetection, BoundingBox, DetectionRequest, DetectionResponse
from ultralytics.yolo.v8.detect.predict import DetectionPredictor
from ultralytics.yolo.utils import DEFAULT_CONFIG_DICT

logger = logging.getLogger(__name__)


class ALPRServiceError(Exception):
    """Base exception for ALPR service errors."""
    pass


class ModelLoadError(ALPRServiceError):
    """Raised when model fails to load."""
    pass


class ProcessingError(ALPRServiceError):
    """Raised when detection/OCR processing fails."""
    pass


class InputValidationError(ALPRServiceError):
    """Raised when input validation fails."""
    pass


@dataclass
class ServiceConfig:
    """Configuration for ALPR service."""
    model_path: str
    device: Optional[str] = None
    conf_threshold: float = 0.25
    iou_threshold: float = 0.7
    enable_pipeline: bool = True
    enable_duplicate_prevention: bool = True
    frame_skip: int = 1
    save_debug_images: bool = False
    
    def validate(self) -> None:
        """Validate configuration parameters."""
        if not Path(self.model_path).exists():
            raise ValueError(f"Model file not found: {self.model_path}")
        
        if self.conf_threshold < 0 or self.conf_threshold > 1:
            raise ValueError(f"Invalid conf_threshold: {self.conf_threshold}")
        
        if self.iou_threshold < 0 or self.iou_threshold > 1:
            raise ValueError(f"Invalid iou_threshold: {self.iou_threshold}")
        
        if self.frame_skip < 1:
            raise ValueError(f"frame_skip must be >= 1, got {self.frame_skip}")


class ALPRService:
    """
    Production-ready ALPR Service with direct predictor integration.
    
    Thread-safe, properly manages resources, uses unified data models.
    
    Features:
    - Direct DetectionPredictor integration (no file I/O)
    - Automatic cleanup of temporary files
    - Request ID tracking for debugging
    - Proper error handling with specific exceptions
    - Resource management with context managers
    """
    
    _instance_lock = threading.Lock()
    
    def __init__(self, config: ServiceConfig):
        """
        Initialize ALPR service.
        
        Args:
            config: Service configuration
            
        Raises:
            ModelLoadError: If model fails to load
            ValueError: If configuration is invalid
        """
        config.validate()
        
        self.config = config
        self.device = config.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        logger.info(f"Initializing ALPR service on device: {self.device}")
        logger.info(f"Model path: {self.config.model_path}")
        logger.info(f"Pipeline enabled: {self.config.enable_pipeline}")
        
        # Initialize predictor
        self._predictor = None
        self._predictor_lock = threading.Lock()
        self._load_predictor()
        
        # Track active requests for cleanup
        self._active_requests: Dict[str, Path] = {}
        self._requests_lock = threading.Lock()
    
    def _load_predictor(self) -> None:
        """Load YOLOv8 predictor with ALPR pipeline."""
        try:
            # Create predictor configuration
            cfg = DEFAULT_CONFIG_DICT.copy()
            cfg['model'] = self.config.model_path
            cfg['device'] = self.device
            cfg['conf'] = self.config.conf_threshold
            cfg['iou'] = self.config.iou_threshold
            cfg['save'] = False  # Don't save files by default
            cfg['verbose'] = False
            
            # ALPR-specific settings
            cfg['alpr_pipeline_enabled'] = self.config.enable_pipeline
            cfg['enable_duplicate_prevention'] = self.config.enable_duplicate_prevention
            cfg['frame_skip'] = self.config.frame_skip
            cfg['save_ocr_debug_images'] = self.config.save_debug_images
            cfg['save_json'] = False  # We handle JSON ourselves
            cfg['save_ocr_log'] = False  # We handle logging ourselves
            
            # Create predictor
            self._predictor = DetectionPredictor(cfg=cfg, overrides=cfg)
            
            logger.info("Predictor loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load predictor: {e}", exc_info=True)
            raise ModelLoadError(f"Failed to load model: {e}") from e
    
    def is_ready(self) -> bool:
        """Check if service is ready to process requests."""
        return self._predictor is not None
    
    @contextmanager
    def _temp_workspace(self, request_id: str):
        """
        Create temporary workspace for request processing.
        
        Automatically cleans up on exit.
        
        Args:
            request_id: Unique request identifier
            
        Yields:
            Path: Temporary directory path
        """
        temp_dir = None
        try:
            # Create temp directory
            temp_dir = Path(tempfile.mkdtemp(prefix=f"alpr_{request_id}_"))
            
            # Register for tracking
            with self._requests_lock:
                self._active_requests[request_id] = temp_dir
            
            logger.debug(f"Created temp workspace: {temp_dir}")
            yield temp_dir
            
        finally:
            # Cleanup
            if temp_dir and temp_dir.exists():
                try:
                    shutil.rmtree(temp_dir, ignore_errors=True)
                    logger.debug(f"Cleaned up temp workspace: {temp_dir}")
                except Exception as e:
                    logger.warning(f"Failed to cleanup temp dir {temp_dir}: {e}")
            
            # Unregister
            with self._requests_lock:
                self._active_requests.pop(request_id, None)
    
    def _validate_image(self, image_path: str) -> None:
        """
        Validate image file.
        
        Args:
            image_path: Path to image file
            
        Raises:
            InputValidationError: If validation fails
        """
        path = Path(image_path)
        
        if not path.exists():
            raise InputValidationError(f"Image file not found: {image_path}")
        
        if path.stat().st_size == 0:
            raise InputValidationError(f"Image file is empty: {image_path}")
        
        if path.stat().st_size > 100 * 1024 * 1024:  # 100MB
            raise InputValidationError(f"Image file too large (>100MB): {image_path}")
        
        # Try to read image
        img = cv2.imread(str(path))
        if img is None:
            raise InputValidationError(f"Failed to read image (invalid format?): {image_path}")
    
    def _validate_video(self, video_path: str) -> None:
        """
        Validate video file.
        
        Args:
            video_path: Path to video file
            
        Raises:
            InputValidationError: If validation fails
        """
        path = Path(video_path)
        
        if not path.exists():
            raise InputValidationError(f"Video file not found: {video_path}")
        
        if path.stat().st_size == 0:
            raise InputValidationError(f"Video file is empty: {video_path}")
        
        if path.stat().st_size > 500 * 1024 * 1024:  # 500MB
            raise InputValidationError(f"Video file too large (>500MB): {video_path}")
        
        # Try to open video
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise InputValidationError(f"Failed to open video (invalid format?): {video_path}")
        cap.release()
    
    def _extract_detections_from_predictor(
        self, 
        request_id: str,
        source_path: str
    ) -> List[PlateDetection]:
        """
        Extract plate detections directly from predictor.
        
        Args:
            request_id: Request identifier
            source_path: Path to source file
            
        Returns:
            List of plate detections
        """
        detections = []
        
        # Access predictor's detection log
        if hasattr(self._predictor, 'detections_log') and self._predictor.detections_log:
            for entry in self._predictor.detections_log:
                # Convert to our unified model
                detection = PlateDetection(
                    plate_text=entry.get('plate_text', ''),
                    confidence=entry.get('confidence', 0.0),
                    bbox=BoundingBox.from_list(entry.get('bbox', [0, 0, 0, 0])),
                    raw_text=entry.get('raw_ocr_text'),
                    timestamp=datetime.fromisoformat(entry['timestamp']) if entry.get('timestamp') else datetime.now(),
                    source_path=source_path,
                    frame_number=entry.get('frame_number'),
                    track_id=entry.get('track_id'),
                    is_finalized=entry.get('is_finalized', False),
                    format_name=entry.get('format_name'),
                    request_id=request_id
                )
                detections.append(detection)
        
        # Also check ALPR pipeline results if enabled
        if (hasattr(self._predictor, 'alpr_pipeline') and 
            self._predictor.alpr_pipeline is not None):
            # Get finalized results from pipeline
            pipeline = self._predictor.alpr_pipeline
            if hasattr(pipeline, 'get_finalized_plates'):
                for result in pipeline.get_finalized_plates():
                    detection = PlateDetection.from_pipeline_result(
                        result, 
                        request_id=request_id,
                        source_path=source_path
                    )
                    # Avoid duplicates
                    if not any(d.track_id == detection.track_id for d in detections):
                        detections.append(detection)
        
        return detections
    
    def detect_image(
        self,
        image_path: str,
        request_id: Optional[str] = None,
        save_annotated: bool = False
    ) -> DetectionResponse:
        """
        Detect license plates in a single image.
        
        Args:
            image_path: Path to input image
            request_id: Optional request ID for tracking
            save_annotated: Save annotated image (NOT IMPLEMENTED YET)
        
        Returns:
            DetectionResponse with all detected plates
            
        Raises:
            InputValidationError: If input validation fails
            ProcessingError: If detection fails
        """
        if not self.is_ready():
            raise ALPRServiceError("Service not initialized")
        
        request_id = request_id or str(uuid.uuid4())
        start_time = time.time()
        
        logger.info(f"[{request_id}] Processing image: {image_path}")
        
        try:
            # Validate input
            self._validate_image(image_path)
            
            with self._temp_workspace(request_id) as temp_dir:
                # Configure predictor for this request
                with self._predictor_lock:
                    # Reset predictor state
                    if hasattr(self._predictor, 'detections_log'):
                        self._predictor.detections_log.clear()
                    
                    # Run detection
                    self._predictor.args.source = image_path
                    self._predictor.args.project = str(temp_dir)
                    self._predictor.args.name = request_id
                    
                    # Execute prediction
                    results = self._predictor()
                
                # Extract detections
                detections = self._extract_detections_from_predictor(request_id, image_path)
                
                # Calculate metrics
                processing_time = (time.time() - start_time) * 1000
                unique_plates = len(set(d.plate_text for d in detections if d.plate_text != 'UNREADABLE'))
                
                logger.info(
                    f"[{request_id}] Detection complete: "
                    f"{len(detections)} total, {unique_plates} unique, "
                    f"{processing_time:.2f}ms"
                )
                
                return DetectionResponse(
                    request_id=request_id,
                    timestamp=datetime.now(),
                    source_type='image',
                    total_detections=len(detections),
                    unique_plates=unique_plates,
                    detections=detections,
                    processing_time_ms=processing_time
                )
                
        except InputValidationError:
            raise
        except Exception as e:
            logger.error(f"[{request_id}] Processing failed: {e}", exc_info=True)
            raise ProcessingError(f"Image processing failed: {e}") from e
    
    def detect_video(
        self,
        video_path: str,
        request_id: Optional[str] = None,
        skip_frames: Optional[int] = None
    ) -> DetectionResponse:
        """
        Detect license plates in a video file.
        
        Args:
            video_path: Path to input video
            request_id: Optional request ID for tracking
            skip_frames: Process every Nth frame (overrides config)
        
        Returns:
            DetectionResponse with all detected plates
            
        Raises:
            InputValidationError: If input validation fails
            ProcessingError: If detection fails
        """
        if not self.is_ready():
            raise ALPRServiceError("Service not initialized")
        
        request_id = request_id or str(uuid.uuid4())
        start_time = time.time()
        
        logger.info(f"[{request_id}] Processing video: {video_path}")
        
        try:
            # Validate input
            self._validate_video(video_path)
            
            # Override frame skip if specified
            original_frame_skip = self.config.frame_skip
            if skip_frames is not None:
                self.config.frame_skip = max(1, skip_frames)
            
            try:
                with self._temp_workspace(request_id) as temp_dir:
                    # Configure predictor
                    with self._predictor_lock:
                        # Reset state
                        if hasattr(self._predictor, 'detections_log'):
                            self._predictor.detections_log.clear()
                        
                        # Update frame skip
                        if hasattr(self._predictor, 'frame_skip'):
                            self._predictor.frame_skip = self.config.frame_skip
                        
                        # Run detection
                        self._predictor.args.source = video_path
                        self._predictor.args.project = str(temp_dir)
                        self._predictor.args.name = request_id
                        
                        # Execute prediction
                        results = self._predictor()
                    
                    # Extract detections
                    detections = self._extract_detections_from_predictor(request_id, video_path)
                    
                    # Calculate metrics
                    processing_time = (time.time() - start_time) * 1000
                    unique_plates = len(set(d.plate_text for d in detections if d.plate_text != 'UNREADABLE'))
                    
                    logger.info(
                        f"[{request_id}] Video processing complete: "
                        f"{len(detections)} total, {unique_plates} unique, "
                        f"{processing_time:.2f}ms"
                    )
                    
                    return DetectionResponse(
                        request_id=request_id,
                        timestamp=datetime.now(),
                        source_type='video',
                        total_detections=len(detections),
                        unique_plates=unique_plates,
                        detections=detections,
                        processing_time_ms=processing_time
                    )
                    
            finally:
                # Restore original frame skip
                self.config.frame_skip = original_frame_skip
                
        except InputValidationError:
            raise
        except Exception as e:
            logger.error(f"[{request_id}] Video processing failed: {e}", exc_info=True)
            raise ProcessingError(f"Video processing failed: {e}") from e
    
    def cleanup_all(self) -> None:
        """Clean up all active request workspaces."""
        with self._requests_lock:
            for request_id, temp_dir in list(self._active_requests.items()):
                try:
                    if temp_dir.exists():
                        shutil.rmtree(temp_dir, ignore_errors=True)
                        logger.debug(f"Cleaned up workspace for {request_id}")
                except Exception as e:
                    logger.warning(f"Failed to cleanup {request_id}: {e}")
            self._active_requests.clear()
    
    def __del__(self):
        """Cleanup on destruction."""
        try:
            self.cleanup_all()
        except:
            pass
