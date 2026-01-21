"""
License Plate Tracker Module

Implements ByteTrack-style object tracking for license plate detections.
Ensures the same physical plate maintains a consistent ID across frames.

Key Features:
- IoU-based association for plate matching
- Track state management (tentative, confirmed, lost)
- Configurable thresholds for tracking behavior
- Support for re-identification of lost tracks

Usage:
    tracker = PlateTracker()
    tracked_plates = tracker.update(detections, frame_id)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class TrackedPlate:
    """
    Represents a tracked license plate across frames.
    
    Attributes:
        track_id: Unique identifier for this track
        bbox: Current bounding box [x1, y1, x2, y2]
        confidence: Detection confidence score
        frame_id: Last frame where this plate was detected
        hit_count: Number of consecutive frames with detection
        miss_count: Number of consecutive frames without detection
        state: Track state ('tentative', 'confirmed', 'lost')
        ocr_text: Latest OCR result for this plate
        ocr_confidence: OCR confidence score
        ocr_history: List of (ocr_text, confidence, frame_id) tuples
        bbox_history: History of bounding boxes for smoothing
    """
    track_id: int
    bbox: np.ndarray
    confidence: float
    frame_id: int
    hit_count: int = 1
    miss_count: int = 0
    state: str = 'tentative'
    ocr_text: str = ''
    ocr_confidence: float = 0.0
    ocr_history: List[Tuple[str, float, int]] = field(default_factory=list)
    bbox_history: List[np.ndarray] = field(default_factory=list)
    
    def __post_init__(self):
        """Ensure bbox is numpy array and initialize history."""
        if not isinstance(self.bbox, np.ndarray):
            self.bbox = np.array(self.bbox, dtype=np.float32)
        # Initialize bbox history with current bbox
        if len(self.bbox_history) == 0:
            self.bbox_history.append(self.bbox.copy())
    
    def update(self, bbox: np.ndarray, confidence: float, frame_id: int):
        """
        Update track with new detection.
        
        Args:
            bbox: New bounding box coordinates [x1, y1, x2, y2]
            confidence: Detection confidence
            frame_id: Current frame number
        """
        self.bbox = np.array(bbox, dtype=np.float32)
        self.confidence = confidence
        self.frame_id = frame_id
        self.hit_count += 1
        self.miss_count = 0
        
        # Add to bbox history (keep last N for smoothing)
        self.bbox_history.append(self.bbox.copy())
        if len(self.bbox_history) > 30:  # Keep 30 frames of history
            self.bbox_history.pop(0)
        
        # Update state based on hit count
        if self.state == 'tentative' and self.hit_count >= 3:
            self.state = 'confirmed'
        elif self.state == 'lost':
            self.state = 'confirmed'
    
    def mark_missed(self, frame_id: int):
        """
        Mark track as missed in current frame.
        
        Args:
            frame_id: Current frame number
        """
        self.miss_count += 1
        self.frame_id = frame_id
        
        # Update state based on miss count
        if self.miss_count >= 30:  # Lost after 30 frames
            self.state = 'lost'
    
    def add_ocr_result(self, text: str, confidence: float, frame_id: int):
        """
        Add OCR result to track history.
        
        Args:
            text: OCR recognized text
            confidence: OCR confidence score
            frame_id: Frame number
        """
        if text and len(text) >= 4:  # Only store meaningful results
            self.ocr_text = text
            self.ocr_confidence = confidence
            self.ocr_history.append((text, confidence, frame_id))
            
            # Keep last 50 OCR results for voting
            if len(self.ocr_history) > 50:
                self.ocr_history.pop(0)
    
    def is_confirmed(self) -> bool:
        """Check if track is confirmed."""
        return self.state == 'confirmed'
    
    def is_lost(self) -> bool:
        """Check if track is lost."""
        return self.state == 'lost' or self.miss_count >= 30
    
    def get_age(self, current_frame: int) -> int:
        """Get track age in frames."""
        return current_frame - self.frame_id


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Compute Intersection over Union (IoU) between two bounding boxes.
    
    Args:
        box1: First bounding box [x1, y1, x2, y2]
        box2: Second bounding box [x1, y1, x2, y2]
    
    Returns:
        float: IoU score between 0 and 1
    """
    # Extract coordinates
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Compute intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    # Check for no intersection
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Compute areas
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    
    # Compute union
    union = area1 + area2 - intersection
    
    if union <= 0:
        return 0.0
    
    return intersection / union


def compute_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """
    Compute IoU matrix between two sets of bounding boxes.
    
    Args:
        boxes1: First set of boxes, shape (N, 4)
        boxes2: Second set of boxes, shape (M, 4)
    
    Returns:
        np.ndarray: IoU matrix of shape (N, M)
    """
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)))
    
    iou_matrix = np.zeros((len(boxes1), len(boxes2)))
    for i, box1 in enumerate(boxes1):
        for j, box2 in enumerate(boxes2):
            iou_matrix[i, j] = compute_iou(box1, box2)
    
    return iou_matrix


def linear_assignment(cost_matrix: np.ndarray, thresh: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    Perform linear assignment (Hungarian algorithm) on cost matrix.
    
    Uses a greedy approach for efficiency. For production, consider
    using scipy.optimize.linear_sum_assignment.
    
    Args:
        cost_matrix: Cost matrix where lower is better (1 - IoU)
        thresh: Maximum cost threshold for valid assignments
    
    Returns:
        Tuple of:
            - matches: List of (row, col) assignment pairs
            - unmatched_rows: List of unmatched row indices
            - unmatched_cols: List of unmatched column indices
    """
    if cost_matrix.size == 0:
        return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))
    
    matches = []
    matched_rows = set()
    matched_cols = set()
    
    # Greedy assignment: pick lowest cost pairs first
    rows, cols = cost_matrix.shape
    
    # Flatten and sort by cost
    indices = []
    for i in range(rows):
        for j in range(cols):
            if cost_matrix[i, j] < thresh:
                indices.append((cost_matrix[i, j], i, j))
    
    indices.sort(key=lambda x: x[0])
    
    for cost, i, j in indices:
        if i not in matched_rows and j not in matched_cols:
            matches.append((i, j))
            matched_rows.add(i)
            matched_cols.add(j)
    
    unmatched_rows = [i for i in range(rows) if i not in matched_rows]
    unmatched_cols = [j for j in range(cols) if j not in matched_cols]
    
    return matches, unmatched_rows, unmatched_cols


class PlateTracker:
    """
    ByteTrack-style tracker for license plate detection consistency.
    
    This tracker assigns consistent IDs to detected license plates across
    frames, enabling temporal analysis and OCR result aggregation.
    
    Features:
    - IoU-based association with two-stage matching
    - Track state management (tentative, confirmed, lost)
    - Configurable thresholds for different scenarios
    - Automatic track cleanup for memory management
    
    Attributes:
        track_thresh: Minimum confidence for track creation
        high_thresh: High confidence threshold for first-stage matching
        match_thresh: IoU threshold for matching
        max_age: Maximum frames before track deletion
        min_hits: Minimum hits before track confirmation
        tracks: Dictionary of active tracks
        next_id: Next available track ID
    """
    
    def __init__(
        self,
        track_thresh: float = 0.4,
        high_thresh: float = 0.6,
        match_thresh: float = 0.5,
        max_age: int = 30,
        min_hits: int = 3
    ):
        """
        Initialize the plate tracker.
        
        Args:
            track_thresh: Minimum confidence for track creation (default: 0.4)
            high_thresh: High confidence threshold for first matching (default: 0.6)
            match_thresh: IoU threshold for matching (default: 0.5)
            max_age: Maximum frames to keep lost tracks (default: 30)
            min_hits: Minimum hits before track confirmation (default: 3)
        """
        self.track_thresh = track_thresh
        self.high_thresh = high_thresh
        self.match_thresh = match_thresh
        self.max_age = max_age
        self.min_hits = min_hits
        
        # Track storage
        self.tracks: Dict[int, TrackedPlate] = {}
        self.next_id = 1
        
        # Statistics
        self.frame_count = 0
        self.total_tracks_created = 0
    
    def update(
        self,
        detections: List[Dict[str, Any]],
        frame_id: int
    ) -> List[TrackedPlate]:
        """
        Update tracker with new detections.
        
        Performs two-stage association:
        1. Match high-confidence detections with confirmed tracks
        2. Match remaining detections with unconfirmed/lost tracks
        
        Args:
            detections: List of detection dicts with keys:
                - 'bbox': [x1, y1, x2, y2]
                - 'confidence': float
                - 'class': int (optional)
            frame_id: Current frame number
        
        Returns:
            List[TrackedPlate]: List of active tracked plates
        """
        self.frame_count = frame_id
        
        if len(detections) == 0:
            # No detections - mark all tracks as missed
            for track in self.tracks.values():
                track.mark_missed(frame_id)
            
            # Remove dead tracks
            self._remove_dead_tracks()
            
            return list(self.tracks.values())
        
        # Extract detection data
        det_bboxes = np.array([d['bbox'] for d in detections])
        det_confs = np.array([d['confidence'] for d in detections])
        
        # Get current track bboxes
        track_ids = list(self.tracks.keys())
        if len(track_ids) > 0:
            track_bboxes = np.array([self.tracks[tid].bbox for tid in track_ids])
        else:
            track_bboxes = np.zeros((0, 4))
        
        # ====== STAGE 1: Match high-confidence detections ======
        high_conf_mask = det_confs >= self.high_thresh
        high_conf_indices = np.where(high_conf_mask)[0]
        low_conf_indices = np.where(~high_conf_mask)[0]
        
        matched_track_indices = set()
        matched_det_indices = set()
        
        if len(high_conf_indices) > 0 and len(track_ids) > 0:
            # Compute IoU matrix for high-confidence detections
            high_det_bboxes = det_bboxes[high_conf_indices]
            iou_matrix = compute_iou_matrix(high_det_bboxes, track_bboxes)
            cost_matrix = 1 - iou_matrix
            
            # Perform assignment
            matches, unmatched_dets, unmatched_tracks = linear_assignment(
                cost_matrix, 1 - self.match_thresh
            )
            
            # Update matched tracks
            for det_idx, track_idx in matches:
                real_det_idx = high_conf_indices[det_idx]
                track_id = track_ids[track_idx]
                
                self.tracks[track_id].update(
                    det_bboxes[real_det_idx],
                    det_confs[real_det_idx],
                    frame_id
                )
                
                matched_track_indices.add(track_idx)
                matched_det_indices.add(real_det_idx)
        
        # ====== STAGE 2: Match low-confidence detections with remaining tracks ======
        remaining_track_indices = [i for i in range(len(track_ids)) if i not in matched_track_indices]
        remaining_det_indices = list(low_conf_indices) + [
            i for i in high_conf_indices if i not in matched_det_indices
        ]
        
        if len(remaining_det_indices) > 0 and len(remaining_track_indices) > 0:
            remaining_det_bboxes = det_bboxes[remaining_det_indices]
            remaining_track_bboxes = track_bboxes[remaining_track_indices]
            
            iou_matrix = compute_iou_matrix(remaining_det_bboxes, remaining_track_bboxes)
            cost_matrix = 1 - iou_matrix
            
            matches, unmatched_dets, unmatched_tracks = linear_assignment(
                cost_matrix, 1 - self.match_thresh * 0.8  # Lower threshold for second stage
            )
            
            for det_idx, track_idx in matches:
                real_det_idx = remaining_det_indices[det_idx]
                real_track_idx = remaining_track_indices[track_idx]
                track_id = track_ids[real_track_idx]
                
                self.tracks[track_id].update(
                    det_bboxes[real_det_idx],
                    det_confs[real_det_idx],
                    frame_id
                )
                
                matched_track_indices.add(real_track_idx)
                matched_det_indices.add(real_det_idx)
        
        # ====== Handle unmatched tracks (mark as missed) ======
        for i, track_id in enumerate(track_ids):
            if i not in matched_track_indices:
                self.tracks[track_id].mark_missed(frame_id)
        
        # ====== Create new tracks for unmatched high-confidence detections ======
        for det_idx in range(len(detections)):
            if det_idx not in matched_det_indices:
                conf = det_confs[det_idx]
                
                # Only create tracks for detections above threshold
                if conf >= self.track_thresh:
                    new_track = TrackedPlate(
                        track_id=self.next_id,
                        bbox=det_bboxes[det_idx],
                        confidence=conf,
                        frame_id=frame_id
                    )
                    self.tracks[self.next_id] = new_track
                    self.next_id += 1
                    self.total_tracks_created += 1
        
        # Remove dead tracks
        self._remove_dead_tracks()
        
        return list(self.tracks.values())
    
    def _remove_dead_tracks(self):
        """Remove tracks that have been lost for too long."""
        dead_ids = [
            track_id for track_id, track in self.tracks.items()
            if track.miss_count > self.max_age
        ]
        for track_id in dead_ids:
            del self.tracks[track_id]
    
    def get_confirmed_tracks(self) -> List[TrackedPlate]:
        """Get only confirmed tracks (state == 'confirmed')."""
        return [t for t in self.tracks.values() if t.is_confirmed()]
    
    def get_track_by_id(self, track_id: int) -> Optional[TrackedPlate]:
        """Get track by ID."""
        return self.tracks.get(track_id)
    
    def get_active_tracks(self) -> List[TrackedPlate]:
        """Get all non-lost tracks."""
        return [t for t in self.tracks.values() if not t.is_lost()]
    
    def reset(self):
        """Reset tracker state."""
        self.tracks.clear()
        self.next_id = 1
        self.frame_count = 0
        self.total_tracks_created = 0
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get tracker statistics."""
        return {
            'total_tracks_created': self.total_tracks_created,
            'active_tracks': len(self.tracks),
            'confirmed_tracks': len(self.get_confirmed_tracks()),
            'frame_count': self.frame_count
        }
