"""
ALPR Pipeline Orchestrator Module

Integrates all stabilization components into a unified pipeline:
- Plate Tracking (ByteTrack-style)
- Bounding Box Smoothing (EMA)
- OCR with Confidence Filtering
- Temporal Majority Voting
- Post-Processing Rules

This module provides a single entry point for processing detections
and producing stable, accurate license plate readings.

Usage:
    pipeline = ALPRPipeline(region='PH')
    results = pipeline.process_frame(frame, detections, frame_id)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
import logging

from .plate_tracker import PlateTracker, TrackedPlate
from .bbox_smoother import BBoxSmoother, AdaptiveBBoxSmoother
from .temporal_voting import TemporalVoter, EditDistanceVoter
from .plate_postprocessor import PlatePostProcessor

logger = logging.getLogger(__name__)


@dataclass
class PlateResult:
    """
    Final result for a detected license plate.
    
    Attributes:
        track_id: Unique track identifier
        plate_text: Final plate text (after all processing)
        confidence: Overall confidence score
        bbox: Smoothed bounding box [x1, y1, x2, y2]
        raw_bbox: Original detection bounding box
        is_finalized: Whether consensus has been reached
        format_name: Matched plate format name (if any)
        frame_id: Frame number of detection
        ocr_raw: Raw OCR output (before post-processing)
        voting_stats: Statistics from temporal voting
    """
    track_id: int
    plate_text: str
    confidence: float
    bbox: np.ndarray
    raw_bbox: np.ndarray
    is_finalized: bool = False
    format_name: Optional[str] = None
    frame_id: int = 0
    ocr_raw: str = ''
    voting_stats: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'track_id': self.track_id,
            'plate_text': self.plate_text,
            'confidence': float(self.confidence),
            'bbox': [float(x) for x in self.bbox],
            'raw_bbox': [float(x) for x in self.raw_bbox],
            'is_finalized': self.is_finalized,
            'format_name': self.format_name,
            'frame_id': self.frame_id,
            'ocr_raw': self.ocr_raw
        }


@dataclass
class PipelineConfig:
    """
    Configuration for the ALPR pipeline.
    
    Attributes:
        region: Region code for plate formats (e.g., 'PH')
        
        # Tracking parameters
        track_thresh: Minimum confidence for track creation
        match_thresh: IoU threshold for matching
        max_track_age: Maximum frames before track deletion
        
        # Smoothing parameters
        smoothing_alpha: EMA alpha (0.0-1.0, higher = less smoothing)
        bbox_padding: Padding percentage to add to bboxes
        use_adaptive_smoothing: Use motion-adaptive smoothing
        
        # Voting parameters
        voting_window: Number of frames for voting
        min_votes: Minimum votes for consensus
        consensus_threshold: Percentage needed for consensus
        use_edit_distance: Use fuzzy matching in voting
        
        # OCR parameters
        min_ocr_confidence: Minimum OCR confidence to accept
        
        # Post-processing
        enable_correction: Enable character correction
        strict_validation: Require exact format match
    """
    region: str = 'PH'
    
    # Tracking
    track_thresh: float = 0.4
    match_thresh: float = 0.5
    max_track_age: int = 30
    
    # Smoothing
    smoothing_alpha: float = 0.7
    bbox_padding: float = 0.08
    use_adaptive_smoothing: bool = True
    
    # Voting
    voting_window: int = 15
    min_votes: int = 5
    consensus_threshold: float = 0.5
    use_edit_distance: bool = True
    
    # OCR
    min_ocr_confidence: float = 0.3
    
    # Post-processing
    enable_correction: bool = True
    strict_validation: bool = False


class ALPRPipeline:
    """
    Unified ALPR (Automatic License Plate Recognition) Pipeline.
    
    Orchestrates all stabilization components to produce consistent,
    accurate license plate readings from video streams.
    
    Pipeline Flow:
    1. Detection → Tracking (assign consistent IDs)
    2. Bounding Box Smoothing (reduce jitter)
    3. OCR on smoothed crops
    4. Confidence Filtering (reject low-quality results)
    5. Temporal Voting (accumulate and vote)
    6. Post-Processing (format rules and corrections)
    7. Final Plate Text
    
    Attributes:
        config: Pipeline configuration
        tracker: Plate tracker instance
        smoother: Bounding box smoother instance
        voter: Temporal voter instance
        postprocessor: Post-processor instance
        ocr_func: OCR function to use (injected)
        results_cache: Cache of recent results
    """
    
    def __init__(
        self,
        config: PipelineConfig = None,
        ocr_func: Callable = None
    ):
        """
        Initialize the ALPR pipeline.
        
        Args:
            config: Pipeline configuration (uses defaults if None)
            ocr_func: OCR function with signature:
                      ocr_func(img, bbox, min_confidence) -> str
        """
        self.config = config or PipelineConfig()
        self.ocr_func = ocr_func
        
        # Initialize components
        self._init_tracker()
        self._init_smoother()
        self._init_voter()
        self._init_postprocessor()
        
        # Results cache: track_id -> PlateResult
        self.results_cache: Dict[int, PlateResult] = {}
        
        # Statistics
        self.frame_count = 0
        self.total_detections = 0
        self.finalized_plates = 0
        
        logger.info(f"ALPRPipeline initialized with config: region={self.config.region}")
    
    def _init_tracker(self):
        """Initialize the plate tracker."""
        self.tracker = PlateTracker(
            track_thresh=self.config.track_thresh,
            match_thresh=self.config.match_thresh,
            max_age=self.config.max_track_age
        )
    
    def _init_smoother(self):
        """Initialize the bounding box smoother."""
        if self.config.use_adaptive_smoothing:
            self.smoother = AdaptiveBBoxSmoother(
                base_alpha=self.config.smoothing_alpha,
                padding_percent=self.config.bbox_padding
            )
        else:
            self.smoother = BBoxSmoother(
                alpha=self.config.smoothing_alpha,
                padding_percent=self.config.bbox_padding
            )
    
    def _init_voter(self):
        """Initialize the temporal voter."""
        if self.config.use_edit_distance:
            self.voter = EditDistanceVoter(
                window_size=self.config.voting_window,
                min_votes=self.config.min_votes,
                min_confidence=self.config.min_ocr_confidence,
                consensus_threshold=self.config.consensus_threshold
            )
        else:
            self.voter = TemporalVoter(
                window_size=self.config.voting_window,
                min_votes=self.config.min_votes,
                min_confidence=self.config.min_ocr_confidence,
                consensus_threshold=self.config.consensus_threshold
            )
    
    def _init_postprocessor(self):
        """Initialize the post-processor."""
        self.postprocessor = PlatePostProcessor(
            region=self.config.region,
            enable_correction=self.config.enable_correction,
            strict_validation=self.config.strict_validation
        )
    
    def process_frame(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        frame_id: int,
        perform_ocr: bool = True
    ) -> List[PlateResult]:
        """
        Process a single frame through the full pipeline.
        
        Args:
            frame: Input image (BGR format)
            detections: List of detection dicts with 'bbox' and 'confidence'
            frame_id: Current frame number
            perform_ocr: Whether to perform OCR (set False for display-only)
        
        Returns:
            List[PlateResult]: Processed plate results
        """
        self.frame_count = frame_id
        self.total_detections += len(detections)
        
        results = []
        image_shape = frame.shape[:2]  # (height, width)
        
        # ====== STEP 1: Update tracker ======
        tracked_plates = self.tracker.update(detections, frame_id)
        
        # Get active track IDs for cleanup
        active_track_ids = [t.track_id for t in tracked_plates]
        
        # ====== STEP 2: Process each tracked plate ======
        for track in tracked_plates:
            # Skip unconfirmed tracks for OCR (save resources)
            if not track.is_confirmed() and track.hit_count < 2:
                continue
            
            # ====== STEP 2a: Smooth bounding box ======
            smoothed_bbox = self.smoother.smooth_with_padding(
                track.track_id,
                track.bbox,
                image_shape
            )
            
            # ====== STEP 2b: Perform OCR (if enabled and function provided) ======
            ocr_text = ''
            ocr_confidence = 0.0
            
            if perform_ocr and self.ocr_func is not None:
                try:
                    ocr_result = self.ocr_func(
                        frame,
                        tuple(smoothed_bbox),
                        self.config.min_ocr_confidence
                    )
                    
                    if isinstance(ocr_result, tuple):
                        ocr_text, ocr_confidence = ocr_result
                    else:
                        ocr_text = ocr_result
                        ocr_confidence = track.confidence
                        
                except Exception as e:
                    logger.error(f"OCR error for track {track.track_id}: {e}")
                    ocr_text = ''
            
            # ====== STEP 2c: Skip low-confidence OCR results ======
            if ocr_confidence < self.config.min_ocr_confidence:
                ocr_text = ''
            
            # ====== STEP 2d: Add to temporal voting ======
            if ocr_text:
                voted_text, voted_conf, is_finalized = self.voter.add_vote(
                    track.track_id,
                    ocr_text,
                    ocr_confidence,
                    frame_id
                )
            else:
                # Get current consensus without adding vote
                voted_text, voted_conf, is_finalized = self.voter.get_current_consensus(
                    track.track_id
                )
            
            # ====== STEP 2e: Apply post-processing ======
            if voted_text:
                processed_text, is_valid, format_name = self.postprocessor.process(
                    voted_text,
                    voted_conf
                )
            else:
                processed_text = ''
                is_valid = False
                format_name = None
            
            # ====== STEP 2f: Create result ======
            result = PlateResult(
                track_id=track.track_id,
                plate_text=processed_text if is_valid else voted_text,
                confidence=voted_conf,
                bbox=smoothed_bbox,
                raw_bbox=track.bbox,
                is_finalized=is_finalized,
                format_name=format_name,
                frame_id=frame_id,
                ocr_raw=ocr_text,
                voting_stats=self.voter.get_voting_stats(track.track_id) or {}
            )
            
            results.append(result)
            
            # Update cache
            self.results_cache[track.track_id] = result
            
            if is_finalized and track.track_id not in self._finalized_set:
                self._finalized_set.add(track.track_id)
                self.finalized_plates += 1
                logger.info(
                    f"Plate finalized: Track {track.track_id} = '{processed_text}' "
                    f"(conf={voted_conf:.2f}, format={format_name})"
                )
        
        # ====== STEP 3: Cleanup stale tracks ======
        self.smoother.cleanup_stale_tracks(active_track_ids)
        self.voter.cleanup_stale_tracks(active_track_ids)
        
        # Remove stale results from cache
        stale_ids = [tid for tid in self.results_cache.keys() if tid not in active_track_ids]
        for tid in stale_ids:
            del self.results_cache[tid]
        
        return results
    
    @property
    def _finalized_set(self) -> set:
        """Set of finalized track IDs (lazy initialization)."""
        if not hasattr(self, '__finalized_set'):
            self.__finalized_set = set()
        return self.__finalized_set
    
    def get_confirmed_plates(self) -> List[PlateResult]:
        """
        Get all currently confirmed plate results.
        
        Returns:
            List of confirmed PlateResult objects
        """
        confirmed_tracks = self.tracker.get_confirmed_tracks()
        return [
            self.results_cache[t.track_id]
            for t in confirmed_tracks
            if t.track_id in self.results_cache
        ]
    
    def get_finalized_plates(self) -> List[PlateResult]:
        """
        Get all finalized (consensus reached) plate results.
        
        Returns:
            List of finalized PlateResult objects
        """
        return [
            result for result in self.results_cache.values()
            if result.is_finalized
        ]
    
    def get_result_by_track(self, track_id: int) -> Optional[PlateResult]:
        """
        Get result for a specific track ID.
        
        Args:
            track_id: Track identifier
        
        Returns:
            PlateResult or None if not found
        """
        return self.results_cache.get(track_id)
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get pipeline statistics.
        
        Returns:
            Dictionary of statistics
        """
        tracker_stats = self.tracker.get_statistics()
        
        return {
            'frame_count': self.frame_count,
            'total_detections': self.total_detections,
            'active_tracks': tracker_stats['active_tracks'],
            'confirmed_tracks': tracker_stats['confirmed_tracks'],
            'total_tracks_created': tracker_stats['total_tracks_created'],
            'finalized_plates': self.finalized_plates,
            'cached_results': len(self.results_cache)
        }
    
    def reset(self):
        """Reset pipeline state (for new video/stream)."""
        self.tracker.reset()
        self.smoother.reset()
        self.voter.reset()
        self.results_cache.clear()
        self._finalized_set.clear()
        
        self.frame_count = 0
        self.total_detections = 0
        self.finalized_plates = 0
        
        logger.info("ALPRPipeline reset")
    
    def set_ocr_function(self, ocr_func: Callable):
        """
        Set or update the OCR function.
        
        Args:
            ocr_func: OCR function with signature:
                      ocr_func(img, bbox, min_confidence) -> str or (str, float)
        """
        self.ocr_func = ocr_func
        logger.info("OCR function updated")


class ALPRPipelineFactory:
    """
    Factory for creating pre-configured ALPR pipelines.
    
    Provides convenience methods for common configurations.
    """
    
    @staticmethod
    def create_default(region: str = 'PH', ocr_func: Callable = None) -> ALPRPipeline:
        """
        Create pipeline with default settings.
        
        Args:
            region: Region code for plate formats
            ocr_func: OCR function to use
        
        Returns:
            ALPRPipeline instance
        """
        config = PipelineConfig(region=region)
        return ALPRPipeline(config, ocr_func)
    
    @staticmethod
    def create_fast(region: str = 'PH', ocr_func: Callable = None) -> ALPRPipeline:
        """
        Create pipeline optimized for speed (less smoothing, faster voting).
        
        Args:
            region: Region code for plate formats
            ocr_func: OCR function to use
        
        Returns:
            ALPRPipeline instance
        """
        config = PipelineConfig(
            region=region,
            smoothing_alpha=0.85,  # Less smoothing
            voting_window=10,  # Shorter voting window
            min_votes=3,  # Fewer votes needed
            consensus_threshold=0.4,  # Lower consensus threshold
            use_adaptive_smoothing=False  # Simpler smoothing
        )
        return ALPRPipeline(config, ocr_func)
    
    @staticmethod
    def create_accurate(region: str = 'PH', ocr_func: Callable = None) -> ALPRPipeline:
        """
        Create pipeline optimized for accuracy (more smoothing, stricter voting).
        
        Args:
            region: Region code for plate formats
            ocr_func: OCR function to use
        
        Returns:
            ALPRPipeline instance
        """
        config = PipelineConfig(
            region=region,
            smoothing_alpha=0.5,  # More smoothing
            voting_window=20,  # Longer voting window
            min_votes=8,  # More votes needed
            consensus_threshold=0.6,  # Higher consensus threshold
            use_edit_distance=True,  # Enable fuzzy matching
            strict_validation=True  # Require format match
        )
        return ALPRPipeline(config, ocr_func)
    
    @staticmethod
    def create_realtime(region: str = 'PH', ocr_func: Callable = None) -> ALPRPipeline:
        """
        Create pipeline for real-time streaming with balanced settings.
        
        Args:
            region: Region code for plate formats
            ocr_func: OCR function to use
        
        Returns:
            ALPRPipeline instance
        """
        config = PipelineConfig(
            region=region,
            track_thresh=0.5,  # Higher track threshold
            max_track_age=45,  # Longer track retention
            smoothing_alpha=0.7,  # Balanced smoothing
            voting_window=12,  # Moderate voting window
            min_votes=4,  # Moderate votes
            use_adaptive_smoothing=True  # Adapt to motion
        )
        return ALPRPipeline(config, ocr_func)
