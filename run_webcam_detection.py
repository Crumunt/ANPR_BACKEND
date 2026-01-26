#!/usr/bin/env python3
"""
Webcam License Plate Detection with Laravel Integration

This script runs real-time license plate detection from a webcam
and sends detected plates to a Laravel application via the Flask API.

Features:
- Real-time webcam detection
- Automatic sending to Laravel webhook
- Duplicate detection prevention
- Configurable detection interval
- Live preview with annotations
- Graceful shutdown

Usage:
    python run_webcam_detection.py
    python run_webcam_detection.py --camera 0 --flask-url http://localhost:5000
    python run_webcam_detection.py --camera 1 --show --save-frames

Author: GitHub Copilot
License: GPL-3.0
"""

import argparse
import logging
import sys
import os
import time
import json
import threading
import queue
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, List, Set
from dataclasses import dataclass, field
import tempfile
import signal

import cv2
import numpy as np
import requests

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


@dataclass
class DetectionConfig:
    """Configuration for webcam detection."""
    camera_id: int = 0
    flask_api_url: str = "http://localhost:5000"
    detection_interval: float = 1.0  # Seconds between detections
    duplicate_cooldown: float = 30.0  # Seconds before same plate can be re-detected
    confidence_threshold: float = 0.7  # Minimum confidence to send to Laravel
    send_to_laravel: bool = True
    save_frames: bool = False
    show_preview: bool = True
    frame_width: int = 1280
    frame_height: int = 720
    output_dir: str = "webcam_captures"
    gate_type: str = ""  # 'entrance', 'exit', etc.
    location: str = ""  # Gate location/name


@dataclass
class PlateCache:
    """Cache for recently detected plates to prevent duplicates."""
    plates: Dict[str, datetime] = field(default_factory=dict)
    cooldown_seconds: float = 30.0
    
    def is_duplicate(self, plate_text: str) -> bool:
        """Check if plate was recently detected."""
        if plate_text in self.plates:
            last_seen = self.plates[plate_text]
            if datetime.now() - last_seen < timedelta(seconds=self.cooldown_seconds):
                return True
        return False
    
    def add_plate(self, plate_text: str):
        """Add plate to cache with current timestamp."""
        self.plates[plate_text] = datetime.now()
    
    def cleanup(self):
        """Remove expired entries."""
        now = datetime.now()
        expired = [
            plate for plate, ts in self.plates.items()
            if now - ts > timedelta(seconds=self.cooldown_seconds * 2)
        ]
        for plate in expired:
            del self.plates[plate]


class WebcamDetector:
    """
    Webcam-based license plate detector with Flask API integration.
    
    Captures frames from webcam, sends to Flask API for detection,
    and forwards results to Laravel.
    """
    
    def __init__(self, config: DetectionConfig):
        """
        Initialize webcam detector.
        
        Args:
            config: Detection configuration
        """
        self.config = config
        self.plate_cache = PlateCache(cooldown_seconds=config.duplicate_cooldown)
        self.running = False
        self.cap = None
        self.last_detection_time = datetime.min
        
        # Statistics
        self.stats = {
            'frames_processed': 0,
            'detections_sent': 0,
            'plates_detected': 0,
            'duplicates_skipped': 0,
            'api_errors': 0,
            'start_time': None
        }
        
        # Create output directory if saving frames
        if config.save_frames:
            Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    
    def check_flask_api(self) -> bool:
        """Check if Flask API is available."""
        try:
            response = requests.get(
                f"{self.config.flask_api_url}/health",
                timeout=5
            )
            if response.status_code == 200:
                data = response.json()
                logger.info(f"Flask API healthy: {data.get('status')}")
                logger.info(f"Model loaded: {data.get('model_loaded')}")
                logger.info(f"Device: {data.get('device')}")
                return data.get('model_loaded', False)
            else:
                logger.warning(f"Flask API returned: {response.status_code}")
                return False
        except requests.exceptions.ConnectionError:
            logger.error(f"Cannot connect to Flask API at {self.config.flask_api_url}")
            return False
        except Exception as e:
            logger.error(f"Error checking Flask API: {e}")
            return False
    
    def initialize_camera(self) -> bool:
        """Initialize webcam capture."""
        logger.info(f"Initializing camera {self.config.camera_id}...")
        
        self.cap = cv2.VideoCapture(self.config.camera_id)
        
        if not self.cap.isOpened():
            logger.error(f"Failed to open camera {self.config.camera_id}")
            return False
        
        # Set resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
        
        # Get actual resolution
        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        
        logger.info(f"Camera initialized: {actual_width}x{actual_height} @ {fps}fps")
        
        return True
    
    def send_frame_to_api(self, frame: np.ndarray) -> Optional[Dict]:
        """
        Send frame to Flask API for detection.
        
        Args:
            frame: OpenCV frame (BGR)
            
        Returns:
            API response dict or None if failed
        """
        try:
            # Encode frame as JPEG
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            
            # Prepare multipart form data
            files = {
                'file': ('webcam_frame.jpg', buffer.tobytes(), 'image/jpeg')
            }
            data = {
                'format': 'json',
                'save_local': 'false',
                'send_laravel': str(self.config.send_to_laravel).lower(),
                'save_image': 'false',
                'camera_id': str(self.config.camera_id),
                'gate_type': self.config.gate_type,
                'location': self.config.location
            }
            
            # Send to Flask API
            response = requests.post(
                f"{self.config.flask_api_url}/api/v1/detect",
                files=files,
                data=data,
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                logger.warning(f"API returned {response.status_code}: {response.text[:100]}")
                self.stats['api_errors'] += 1
                return None
                
        except requests.exceptions.Timeout:
            logger.warning("API request timed out")
            self.stats['api_errors'] += 1
            return None
        except Exception as e:
            logger.error(f"Error sending to API: {e}")
            self.stats['api_errors'] += 1
            return None
    
    def process_detections(self, api_response: Dict, frame: np.ndarray) -> List[Dict]:
        """
        Process API response and filter detections.
        
        Args:
            api_response: Response from Flask API
            frame: Original frame for annotation
            
        Returns:
            List of valid (non-duplicate) detections
        """
        valid_detections = []
        
        detections = api_response.get('detections', [])
        
        for detection in detections:
            plate_text = detection.get('plate_text', '')
            confidence = detection.get('confidence', 0)
            
            # Skip unreadable plates
            if plate_text == 'UNREADABLE' or not plate_text:
                continue
            
            # Skip low confidence
            if confidence < self.config.confidence_threshold:
                logger.debug(f"Skipping low confidence: {plate_text} ({confidence:.2f})")
                continue
            
            # Check for duplicates
            if self.plate_cache.is_duplicate(plate_text):
                logger.debug(f"Skipping duplicate: {plate_text}")
                self.stats['duplicates_skipped'] += 1
                continue
            
            # Add to cache and valid list
            self.plate_cache.add_plate(plate_text)
            valid_detections.append(detection)
            self.stats['plates_detected'] += 1
            
            logger.info(f"🚗 Detected: {plate_text} (confidence: {confidence:.2f})")
            
            # Save frame if configured
            if self.config.save_frames:
                self.save_detection_frame(frame, detection)
        
        return valid_detections
    
    def save_detection_frame(self, frame: np.ndarray, detection: Dict):
        """Save frame with detection annotation."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        plate_text = detection.get('plate_text', 'unknown')
        filename = f"{timestamp}_{plate_text}.jpg"
        filepath = Path(self.config.output_dir) / filename
        
        # Draw annotation
        annotated = frame.copy()
        bbox = detection.get('bbox', {})
        if bbox:
            x1 = int(bbox.get('x1', 0))
            y1 = int(bbox.get('y1', 0))
            x2 = int(bbox.get('x2', 0))
            y2 = int(bbox.get('y2', 0))
            
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, plate_text, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        cv2.imwrite(str(filepath), annotated)
        logger.debug(f"Saved detection frame: {filepath}")
    
    def draw_overlay(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """Draw detection overlay on frame."""
        annotated = frame.copy()
        
        # Draw detections
        for detection in detections:
            plate_text = detection.get('plate_text', '')
            confidence = detection.get('confidence', 0)
            bbox = detection.get('bbox', {})
            
            if bbox:
                x1 = int(bbox.get('x1', 0))
                y1 = int(bbox.get('y1', 0))
                x2 = int(bbox.get('x2', 0))
                y2 = int(bbox.get('y2', 0))
                
                # Draw bounding box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw label background
                label = f"{plate_text} ({confidence:.2f})"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(annotated, (x1, y1 - 25), (x1 + w, y1), (0, 255, 0), -1)
                cv2.putText(annotated, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # Draw stats overlay
        self.draw_stats_overlay(annotated)
        
        return annotated
    
    def draw_stats_overlay(self, frame: np.ndarray):
        """Draw statistics overlay."""
        h, w = frame.shape[:2]
        
        # Background for stats
        cv2.rectangle(frame, (10, 10), (300, 120), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (300, 120), (255, 255, 255), 1)
        
        # Stats text
        y = 30
        stats_lines = [
            f"Plates Detected: {self.stats['plates_detected']}",
            f"Detections Sent: {self.stats['detections_sent']}",
            f"Duplicates Skipped: {self.stats['duplicates_skipped']}",
            f"API Errors: {self.stats['api_errors']}"
        ]
        
        for line in stats_lines:
            cv2.putText(frame, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (255, 255, 255), 1)
            y += 22
    
    def run(self):
        """Main detection loop."""
        # Check API availability
        if not self.check_flask_api():
            logger.error("Flask API is not available. Please start it first.")
            logger.info(f"Expected API at: {self.config.flask_api_url}")
            return
        
        # Initialize camera
        if not self.initialize_camera():
            return
        
        self.running = True
        self.stats['start_time'] = datetime.now()
        
        logger.info("=" * 60)
        logger.info("Starting webcam detection")
        logger.info(f"Detection interval: {self.config.detection_interval}s")
        logger.info(f"Duplicate cooldown: {self.config.duplicate_cooldown}s")
        logger.info(f"Send to Laravel: {self.config.send_to_laravel}")
        logger.info("Press 'q' to quit, 's' to force send frame")
        logger.info("=" * 60)
        
        last_detections = []
        
        try:
            while self.running:
                # Read frame
                ret, frame = self.cap.read()
                if not ret:
                    logger.warning("Failed to read frame")
                    time.sleep(0.1)
                    continue
                
                self.stats['frames_processed'] += 1
                current_time = datetime.now()
                
                # Check if it's time for detection
                time_since_last = (current_time - self.last_detection_time).total_seconds()
                should_detect = time_since_last >= self.config.detection_interval
                
                if should_detect:
                    self.last_detection_time = current_time
                    
                    # Send frame to API
                    api_response = self.send_frame_to_api(frame)
                    
                    if api_response:
                        self.stats['detections_sent'] += 1
                        last_detections = api_response.get('detections', [])
                        
                        # Process detections
                        valid = self.process_detections(api_response, frame)
                        
                        if valid and self.config.send_to_laravel:
                            logger.info(f"✅ Sent {len(valid)} plate(s) to Laravel")
                    
                    # Cleanup old cache entries
                    self.plate_cache.cleanup()
                
                # Show preview if enabled
                if self.config.show_preview:
                    display_frame = self.draw_overlay(frame, last_detections)
                    cv2.imshow('ALPR Webcam Detection', display_frame)
                    
                    # Handle key presses
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        logger.info("Quit requested")
                        break
                    elif key == ord('s'):
                        # Force send current frame
                        logger.info("Force sending current frame...")
                        api_response = self.send_frame_to_api(frame)
                        if api_response:
                            self.process_detections(api_response, frame)
                
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            self.stop()
    
    def stop(self):
        """Stop detection and cleanup."""
        self.running = False
        
        if self.cap:
            self.cap.release()
        
        cv2.destroyAllWindows()
        
        # Print final stats
        self.print_stats()
    
    def print_stats(self):
        """Print final statistics."""
        if self.stats['start_time']:
            duration = datetime.now() - self.stats['start_time']
            
            logger.info("=" * 60)
            logger.info("Session Statistics")
            logger.info("=" * 60)
            logger.info(f"Duration: {duration}")
            logger.info(f"Frames Processed: {self.stats['frames_processed']}")
            logger.info(f"Detections Sent: {self.stats['detections_sent']}")
            logger.info(f"Plates Detected: {self.stats['plates_detected']}")
            logger.info(f"Duplicates Skipped: {self.stats['duplicates_skipped']}")
            logger.info(f"API Errors: {self.stats['api_errors']}")
            logger.info("=" * 60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Webcam License Plate Detection with Laravel Integration',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_webcam_detection.py
  python run_webcam_detection.py --camera 1 --show
  python run_webcam_detection.py --flask-url http://192.168.1.100:5000
  python run_webcam_detection.py --interval 2.0 --cooldown 60
        """
    )
    
    parser.add_argument(
        '--camera', '-c',
        type=int,
        default=0,
        help='Camera ID (default: 0)'
    )
    
    parser.add_argument(
        '--flask-url', '-f',
        type=str,
        default='http://localhost:5000',
        help='Flask API URL (default: http://localhost:5000)'
    )
    
    parser.add_argument(
        '--interval', '-i',
        type=float,
        default=1.0,
        help='Detection interval in seconds (default: 1.0)'
    )
    
    parser.add_argument(
        '--cooldown',
        type=float,
        default=30.0,
        help='Duplicate detection cooldown in seconds (default: 30.0)'
    )
    
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.7,
        help='Minimum confidence threshold (default: 0.7)'
    )
    
    parser.add_argument(
        '--no-laravel',
        action='store_true',
        help='Disable sending to Laravel'
    )
    
    parser.add_argument(
        '--save-frames',
        action='store_true',
        help='Save frames with detections'
    )
    
    parser.add_argument(
        '--show',
        action='store_true',
        default=True,
        help='Show preview window (default: True)'
    )
    
    parser.add_argument(
        '--no-show',
        action='store_true',
        help='Disable preview window'
    )
    
    parser.add_argument(
        '--width',
        type=int,
        default=1280,
        help='Frame width (default: 1280)'
    )
    
    parser.add_argument(
        '--height',
        type=int,
        default=720,
        help='Frame height (default: 720)'
    )
    
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='webcam_captures',
        help='Output directory for saved frames'
    )
    
    parser.add_argument(
        '--gate-type', '-g',
        type=str,
        default='',
        help='Gate type: entrance, exit, etc.'
    )
    
    parser.add_argument(
        '--location', '-l',
        type=str,
        default='',
        help='Location/name of the gate'
    )
    
    args = parser.parse_args()
    
    # Build config
    config = DetectionConfig(
        camera_id=args.camera,
        flask_api_url=args.flask_url,
        detection_interval=args.interval,
        duplicate_cooldown=args.cooldown,
        confidence_threshold=args.confidence,
        send_to_laravel=not args.no_laravel,
        save_frames=args.save_frames,
        show_preview=not args.no_show,
        frame_width=args.width,
        frame_height=args.height,
        output_dir=args.output_dir,
        gate_type=args.gate_type,
        location=args.location
    )
    
    # Create and run detector
    detector = WebcamDetector(config)
    
    # Handle signals for graceful shutdown
    def signal_handler(sig, frame):
        logger.info("Shutdown signal received")
        detector.stop()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Run detector
    detector.run()


if __name__ == '__main__':
    main()
