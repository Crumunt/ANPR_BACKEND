"""
ALPR Service Module

Provides a service layer for license plate detection and recognition.
Wraps the YOLOv8 predictor and OCR functionality into a clean API.

Author: GitHub Copilot
License: GPL-3.0
"""

import os
import sys
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any
import cv2
import torch
import numpy as np

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from ultralytics.yolo.engine.model import YOLO

logger = logging.getLogger(__name__)


@dataclass
class ALPRResult:
    """Container for ALPR detection result."""
    plate_text: str
    confidence: float
    bbox: Optional[List[float]] = None  # [x1, y1, x2, y2]
    raw_text: Optional[str] = None
    timestamp: Optional[datetime] = None
    image_path: Optional[str] = None
    frame_number: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        return {
            'plate_text': self.plate_text,
            'confidence': round(self.confidence, 4) if self.confidence else None,
            'bbox': {
                'x1': round(self.bbox[0], 2) if self.bbox else None,
                'y1': round(self.bbox[1], 2) if self.bbox else None,
                'x2': round(self.bbox[2], 2) if self.bbox else None,
                'y2': round(self.bbox[3], 2) if self.bbox else None,
            } if self.bbox else None,
            'raw_text': self.raw_text,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            'image_path': self.image_path,
            'frame_number': self.frame_number
        }


class ALPRService:
    """
    Service for Automatic License Plate Recognition.
    
    Handles model loading, image/video processing, and result extraction.
    """
    
    def __init__(
        self,
        model_path: str,
        device: str = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.7
    ):
        """
        Initialize ALPR service.
        
        Args:
            model_path: Path to YOLOv8 model weights
            device: Device to run on ('cpu', 'cuda', or None for auto)
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # Determine device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        logger.info(f"Initializing ALPR service on device: {self.device}")
        logger.info(f"Model path: {self.model_path}")
        
        # Load model
        self.model = None
        self._load_model()
        
        # Initialize OCR (lazy loading)
        self._ocr_reader = None
    
    def _load_model(self):
        """Load YOLOv8 model."""
        try:
            if not Path(self.model_path).exists():
                raise FileNotFoundError(f"Model file not found: {self.model_path}")
            
            self.model = YOLO(self.model_path)
            
            # Ensure overrides is properly initialized
            if not hasattr(self.model, 'overrides') or self.model.overrides is None:
                logger.warning("Model overrides not set, initializing with defaults")
                self.model.overrides = {
                    'task': 'detect',
                    'mode': 'predict',
                    'model': self.model_path,
                    'device': self.device
                }
            
            logger.info("Model loaded successfully")
            logger.info(f"Model task: {self.model.task}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def _get_ocr_reader(self):
        """Lazy load OCR reader."""
        if self._ocr_reader is None:
            try:
                import easyocr
                logger.info("Initializing OCR reader...")
                self._ocr_reader = easyocr.Reader(
                    ['en'],
                    gpu=self.device == 'cuda',
                    verbose=False
                )
                logger.info("OCR reader initialized")
            except Exception as e:
                logger.error(f"Failed to initialize OCR: {e}")
                raise
        return self._ocr_reader
    
    def is_ready(self) -> bool:
        """Check if service is ready."""
        return self.model is not None
    
    def _run_ocr(self, plate_img: np.ndarray) -> tuple[str, float, str]:
        """
        Run OCR on plate image.
        
        Args:
            plate_img: Cropped plate image (numpy array)
        
        Returns:
            tuple: (cleaned_text, confidence, raw_text)
        """
        try:
            ocr_reader = self._get_ocr_reader()
            
            # Run OCR
            results = ocr_reader.readtext(
                plate_img,
                detail=1,
                paragraph=False,
                allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
            )
            
            if not results:
                return "UNREADABLE", 0.0, ""
            
            # Get best result (highest confidence)
            best_result = max(results, key=lambda x: x[2])
            raw_text = best_result[1]
            confidence = best_result[2]
            
            # Clean text (uppercase, remove non-alphanumeric)
            cleaned_text = ''.join(c for c in raw_text.upper() if c.isalnum())
            
            # Validate length
            if len(cleaned_text) < 4 or len(cleaned_text) > 10:
                return "UNREADABLE", confidence, raw_text
            
            return cleaned_text, confidence, raw_text
            
        except Exception as e:
            logger.error(f"OCR error: {e}")
            return "UNREADABLE", 0.0, ""
    
    def detect_image(
        self,
        image_path: str,
        save_annotated: bool = False,
        output_dir: str = None
    ) -> List[ALPRResult]:
        """
        Detect license plates in a single image.
        
        Args:
            image_path: Path to input image
            save_annotated: Save annotated image
            output_dir: Output directory for annotated image
        
        Returns:
            List of ALPR results
        """
        if not self.is_ready():
            raise RuntimeError("ALPR service not ready")
        
        try:
            # Read image
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Failed to read image: {image_path}")
            
            # Run detection - pass video path directly to predictor
            # The predictor will handle frame extraction and processing
            results = self.model.predict(
                source=image_path,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                device=self.device,
                save=save_annotated,
                project=output_dir if output_dir else None,
                verbose=False
            )
            
            alpr_results = []
            
            # Skip if no results
            if results is None:
                return alpr_results
            
            # The custom predictor returns tensors, not Results objects
            # We need to check if OCR results are saved instead
            # For now, check if results were saved to disk
            ocr_results_file = Path('runs/detect/predict/ocr_results.txt')
            if ocr_results_file.exists():
                # Read OCR results from file
                logger.info(f"Reading OCR results from {ocr_results_file}")
                try:
                    with open(ocr_results_file, 'r') as f:
                        for line in f:
                            if line.strip():
                                # Parse line - format may vary
                                parts = line.strip().split()
                                if len(parts) >= 2:
                                    plate_text = parts[0]
                                    confidence = float(parts[1]) if len(parts) > 1 else 0.0
                                    
                                    alpr_results.append(ALPRResult(
                                        plate_text=plate_text,
                                        confidence=confidence,
                                        bbox=None,
                                        raw_text=plate_text,
                                        timestamp=datetime.now(),
                                        image_path=image_path
                                    ))
                except Exception as e:
                    logger.error(f"Error reading OCR results: {e}")
            
            # If no results from file, return empty list
            if not alpr_results:
                logger.warning("No detections found")
                return alpr_results
            
            return alpr_results
            
        except Exception as e:
            logger.error(f"Error processing image: {e}")
            raise
    
    def detect_video(
        self,
        video_path: str,
        output_dir: str = None,
        skip_frames: int = 1,
        save_annotated: bool = False
    ) -> List[ALPRResult]:
        """
        Detect license plates in a video.
        
        Args:
            video_path: Path to input video
            output_dir: Output directory
            skip_frames: Process every Nth frame
            save_annotated: Save annotated video
        
        Returns:
            List of ALPR results
        """
        if not self.is_ready():
            raise RuntimeError("ALPR service not ready")
        
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Failed to open video: {video_path}")
            
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            logger.info(f"Processing video: {total_frames} frames, {fps} fps")
            
            # Close the video capture - we'll let the predictor handle it
            cap.release()
            
            # Run detection on entire video - the predictor handles frame extraction
            results = self.model.predict(
                source=video_path,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                device=self.device,
                save=save_annotated,
                project=output_dir if output_dir else None,
                verbose=False
            )
            
            alpr_results = []
            
            # The custom predictor returns tensors and saves results to disk
            # Check if OCR results were saved
            ocr_results_file = Path('runs/detect/predict/ocr_results.txt')
            if ocr_results_file.exists():
                logger.info(f"Reading OCR results from {ocr_results_file}")
                try:
                    with open(ocr_results_file, 'r') as f:
                        frame_num = 0
                        for line in f:
                            if line.strip():
                                # Parse line - format may vary
                                parts = line.strip().split()
                                if len(parts) >= 2:
                                    plate_text = parts[0]
                                    confidence = float(parts[1]) if len(parts) > 1 else 0.0
                                    
                                    alpr_results.append(ALPRResult(
                                        plate_text=plate_text,
                                        confidence=confidence,
                                        bbox=None,
                                        raw_text=plate_text,
                                        timestamp=datetime.now(),
                                        image_path=video_path,
                                        frame_number=frame_num
                                    ))
                                    frame_num += 1
                except Exception as e:
                    logger.error(f"Error reading OCR results: {e}")
            
            # If no results from file, log warning
            if not alpr_results:
                logger.warning("No detections found in video")
            
            logger.info(f"Video processing complete: {len(alpr_results)} detections")
            return alpr_results
            
        except Exception as e:
            logger.error(f"Error processing video: {e}", exc_info=True)
            raise
