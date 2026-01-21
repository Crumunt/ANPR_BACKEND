"""
Bounding Box Smoother Module

Implements bounding box stabilization using Exponential Moving Average (EMA)
to reduce jitter in detected license plate coordinates.

Key Features:
- EMA-based smoothing for temporal consistency
- Configurable smoothing factor (alpha)
- Optional padding for better OCR coverage
- Support for per-track smoothing history

Usage:
    smoother = BBoxSmoother(alpha=0.7, padding_percent=0.05)
    smoothed_bbox = smoother.smooth(track_id, raw_bbox)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class SmoothingState:
    """
    State for a single bounding box being smoothed.
    
    Attributes:
        smoothed_bbox: Current smoothed bounding box
        raw_history: History of raw bounding boxes
        frame_count: Number of frames this box has been tracked
    """
    smoothed_bbox: np.ndarray
    raw_history: List[np.ndarray]
    frame_count: int = 1
    
    def __post_init__(self):
        if not isinstance(self.smoothed_bbox, np.ndarray):
            self.smoothed_bbox = np.array(self.smoothed_bbox, dtype=np.float32)


class BBoxSmoother:
    """
    Bounding box smoother using Exponential Moving Average (EMA).
    
    Reduces bounding box jitter by applying temporal smoothing to
    detected coordinates. This prevents OCR errors caused by
    frame-to-frame variations in detection positions.
    
    The smoothing formula:
        smoothed = alpha * new_value + (1 - alpha) * previous_smoothed
    
    Higher alpha values (closer to 1) give more weight to new detections,
    resulting in faster response but less smoothing.
    Lower alpha values give more weight to history, resulting in
    smoother output but slower response to movement.
    
    Attributes:
        alpha: Smoothing factor (0.0 to 1.0)
        padding_percent: Padding to add around bounding box (0.0 to 0.2)
        min_padding_pixels: Minimum padding in pixels
        states: Dictionary mapping track_id to SmoothingState
        max_history: Maximum history length to maintain
    """
    
    def __init__(
        self,
        alpha: float = 0.7,
        padding_percent: float = 0.05,
        min_padding_pixels: int = 5,
        max_history: int = 30
    ):
        """
        Initialize the bounding box smoother.
        
        Args:
            alpha: EMA smoothing factor (0.0-1.0). Higher = less smoothing.
                   Recommended: 0.6-0.8 for vehicle plates.
            padding_percent: Percentage of bbox size to add as padding (0.0-0.2).
                            Recommended: 0.05-0.10 (5-10%).
            min_padding_pixels: Minimum padding in pixels.
            max_history: Maximum history frames to keep.
        """
        self.alpha = max(0.1, min(1.0, alpha))
        self.padding_percent = max(0.0, min(0.2, padding_percent))
        self.min_padding_pixels = max(0, min_padding_pixels)
        self.max_history = max(5, max_history)
        
        # State storage: track_id -> SmoothingState
        self.states: Dict[int, SmoothingState] = {}
        
        logger.info(
            f"BBoxSmoother initialized: alpha={self.alpha}, "
            f"padding={self.padding_percent*100:.0f}%, "
            f"min_padding={self.min_padding_pixels}px"
        )
    
    def smooth(
        self,
        track_id: int,
        raw_bbox: np.ndarray,
        image_shape: Tuple[int, int] = None
    ) -> np.ndarray:
        """
        Apply smoothing to a bounding box.
        
        Args:
            track_id: Unique identifier for this track
            raw_bbox: Raw bounding box [x1, y1, x2, y2]
            image_shape: Optional (height, width) to clamp bbox
        
        Returns:
            np.ndarray: Smoothed bounding box [x1, y1, x2, y2]
        """
        raw_bbox = np.array(raw_bbox, dtype=np.float32)
        
        if track_id not in self.states:
            # First detection - initialize state
            self.states[track_id] = SmoothingState(
                smoothed_bbox=raw_bbox.copy(),
                raw_history=[raw_bbox.copy()]
            )
            smoothed = raw_bbox.copy()
        else:
            state = self.states[track_id]
            
            # Apply EMA smoothing
            smoothed = self.alpha * raw_bbox + (1 - self.alpha) * state.smoothed_bbox
            
            # Update state
            state.smoothed_bbox = smoothed.copy()
            state.raw_history.append(raw_bbox.copy())
            state.frame_count += 1
            
            # Trim history
            if len(state.raw_history) > self.max_history:
                state.raw_history.pop(0)
        
        # Clamp to image bounds if provided
        if image_shape is not None:
            h, w = image_shape
            smoothed = self._clamp_bbox(smoothed, w, h)
        
        return smoothed
    
    def smooth_with_padding(
        self,
        track_id: int,
        raw_bbox: np.ndarray,
        image_shape: Tuple[int, int] = None
    ) -> np.ndarray:
        """
        Apply smoothing and add padding to bounding box.
        
        Padding helps capture characters at the edges of the plate
        that might otherwise be cut off by tight bounding boxes.
        
        Args:
            track_id: Unique identifier for this track
            raw_bbox: Raw bounding box [x1, y1, x2, y2]
            image_shape: Optional (height, width) to clamp bbox
        
        Returns:
            np.ndarray: Smoothed and padded bounding box [x1, y1, x2, y2]
        """
        # First smooth
        smoothed = self.smooth(track_id, raw_bbox, image_shape)
        
        # Then add padding
        padded = self._add_padding(smoothed)
        
        # Clamp again after padding
        if image_shape is not None:
            h, w = image_shape
            padded = self._clamp_bbox(padded, w, h)
        
        return padded
    
    def _add_padding(self, bbox: np.ndarray) -> np.ndarray:
        """
        Add padding to bounding box.
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
        
        Returns:
            np.ndarray: Padded bounding box
        """
        x1, y1, x2, y2 = bbox
        
        width = x2 - x1
        height = y2 - y1
        
        # Calculate padding (percentage of size or minimum)
        pad_x = max(self.min_padding_pixels, width * self.padding_percent)
        pad_y = max(self.min_padding_pixels, height * self.padding_percent)
        
        # Apply padding
        padded = np.array([
            x1 - pad_x,
            y1 - pad_y,
            x2 + pad_x,
            y2 + pad_y
        ], dtype=np.float32)
        
        return padded
    
    def _clamp_bbox(self, bbox: np.ndarray, width: int, height: int) -> np.ndarray:
        """
        Clamp bounding box to image bounds.
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
            width: Image width
            height: Image height
        
        Returns:
            np.ndarray: Clamped bounding box
        """
        clamped = bbox.copy()
        clamped[0] = max(0, min(width - 1, clamped[0]))   # x1
        clamped[1] = max(0, min(height - 1, clamped[1]))  # y1
        clamped[2] = max(0, min(width, clamped[2]))       # x2
        clamped[3] = max(0, min(height, clamped[3]))      # y2
        
        # Ensure valid box (x2 > x1, y2 > y1)
        if clamped[2] <= clamped[0]:
            clamped[2] = clamped[0] + 1
        if clamped[3] <= clamped[1]:
            clamped[3] = clamped[1] + 1
        
        return clamped
    
    def get_smoothing_stats(self, track_id: int) -> Optional[Dict]:
        """
        Get smoothing statistics for a track.
        
        Args:
            track_id: Track identifier
        
        Returns:
            Dictionary with smoothing stats or None if track not found
        """
        if track_id not in self.states:
            return None
        
        state = self.states[track_id]
        
        # Calculate jitter (variance in raw bboxes)
        if len(state.raw_history) > 1:
            raw_array = np.array(state.raw_history)
            jitter = np.std(raw_array, axis=0)
        else:
            jitter = np.zeros(4)
        
        return {
            'frame_count': state.frame_count,
            'history_length': len(state.raw_history),
            'jitter_x1': float(jitter[0]),
            'jitter_y1': float(jitter[1]),
            'jitter_x2': float(jitter[2]),
            'jitter_y2': float(jitter[3]),
            'avg_jitter': float(np.mean(jitter))
        }
    
    def remove_track(self, track_id: int):
        """Remove a track from the smoother."""
        if track_id in self.states:
            del self.states[track_id]
    
    def cleanup_stale_tracks(self, active_track_ids: List[int]):
        """
        Remove tracks that are no longer active.
        
        Args:
            active_track_ids: List of currently active track IDs
        """
        active_set = set(active_track_ids)
        stale_ids = [tid for tid in self.states.keys() if tid not in active_set]
        for tid in stale_ids:
            del self.states[tid]
    
    def reset(self):
        """Reset all smoothing states."""
        self.states.clear()


class AdaptiveBBoxSmoother(BBoxSmoother):
    """
    Adaptive bounding box smoother that adjusts alpha based on motion.
    
    When the detected plate is moving quickly, uses higher alpha
    (less smoothing) to follow the motion. When stationary, uses
    lower alpha (more smoothing) for stability.
    
    This provides the best of both worlds: responsive tracking during
    motion and stable bounding boxes when stationary.
    """
    
    def __init__(
        self,
        base_alpha: float = 0.7,
        min_alpha: float = 0.3,
        max_alpha: float = 0.95,
        motion_threshold: float = 20.0,
        **kwargs
    ):
        """
        Initialize adaptive smoother.
        
        Args:
            base_alpha: Base smoothing factor
            min_alpha: Minimum alpha (most smoothing)
            max_alpha: Maximum alpha (least smoothing)
            motion_threshold: Pixel movement to trigger max alpha
            **kwargs: Additional arguments passed to BBoxSmoother
        """
        super().__init__(alpha=base_alpha, **kwargs)
        self.base_alpha = base_alpha
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self.motion_threshold = motion_threshold
    
    def smooth(
        self,
        track_id: int,
        raw_bbox: np.ndarray,
        image_shape: Tuple[int, int] = None
    ) -> np.ndarray:
        """
        Apply adaptive smoothing based on motion.
        
        Args:
            track_id: Unique identifier for this track
            raw_bbox: Raw bounding box [x1, y1, x2, y2]
            image_shape: Optional (height, width) to clamp bbox
        
        Returns:
            np.ndarray: Smoothed bounding box
        """
        raw_bbox = np.array(raw_bbox, dtype=np.float32)
        
        if track_id in self.states:
            # Calculate motion from previous position
            prev_bbox = self.states[track_id].smoothed_bbox
            motion = np.mean(np.abs(raw_bbox - prev_bbox))
            
            # Adapt alpha based on motion
            # More motion = higher alpha (less smoothing)
            motion_factor = min(1.0, motion / self.motion_threshold)
            adaptive_alpha = self.min_alpha + motion_factor * (self.max_alpha - self.min_alpha)
            
            # Temporarily set alpha
            original_alpha = self.alpha
            self.alpha = adaptive_alpha
            result = super().smooth(track_id, raw_bbox, image_shape)
            self.alpha = original_alpha
            
            return result
        else:
            return super().smooth(track_id, raw_bbox, image_shape)
