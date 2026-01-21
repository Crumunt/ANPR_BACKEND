"""
Temporal Majority Voting Module

Implements temporal voting for OCR result stabilization across frames.
Accumulates OCR results over time and selects the most consistent reading.

Key Features:
- Character-level voting for partial matches
- String-level voting for exact matches
- Confidence-weighted voting
- Configurable voting window and thresholds

Usage:
    voter = TemporalVoter(window_size=15, min_votes=3)
    stable_text = voter.vote(track_id, ocr_text, confidence)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict, Counter
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class VotingState:
    """
    Voting state for a single tracked plate.
    
    Attributes:
        ocr_history: List of (text, confidence, frame_id) tuples
        final_text: Current consensus text
        final_confidence: Confidence in consensus
        vote_counts: Counter for string-level votes
        char_votes: Per-position character votes
        is_finalized: Whether consensus has been reached
    """
    ocr_history: List[Tuple[str, float, int]] = field(default_factory=list)
    final_text: str = ''
    final_confidence: float = 0.0
    vote_counts: Counter = field(default_factory=Counter)
    char_votes: Dict[int, Counter] = field(default_factory=lambda: defaultdict(Counter))
    is_finalized: bool = False
    finalized_at_frame: int = -1


class TemporalVoter:
    """
    Temporal majority voting for OCR result stabilization.
    
    Instead of trusting single-frame OCR output, this class accumulates
    results over multiple frames and uses voting to determine the most
    likely correct plate text.
    
    Voting Methods:
    1. String-Level Voting: Count exact string matches
    2. Character-Level Voting: Vote per character position
    3. Confidence-Weighted: Weight votes by OCR confidence
    
    Attributes:
        window_size: Number of frames to consider for voting
        min_votes: Minimum votes needed for consensus
        min_confidence: Minimum OCR confidence to accept
        consensus_threshold: Percentage of votes needed for consensus
        use_confidence_weighting: Weight votes by confidence
        states: Per-track voting states
    """
    
    def __init__(
        self,
        window_size: int = 15,
        min_votes: int = 5,
        min_confidence: float = 0.3,
        consensus_threshold: float = 0.5,
        use_confidence_weighting: bool = True,
        finalize_after_consensus: bool = True
    ):
        """
        Initialize the temporal voter.
        
        Args:
            window_size: Number of frames to consider (default: 15)
            min_votes: Minimum votes for valid consensus (default: 5)
            min_confidence: Minimum OCR confidence to accept (default: 0.3)
            consensus_threshold: Percentage needed for consensus (default: 0.5)
            use_confidence_weighting: Weight votes by confidence (default: True)
            finalize_after_consensus: Lock result after consensus (default: True)
        """
        self.window_size = max(5, window_size)
        self.min_votes = max(2, min_votes)
        self.min_confidence = max(0.0, min(1.0, min_confidence))
        self.consensus_threshold = max(0.3, min(1.0, consensus_threshold))
        self.use_confidence_weighting = use_confidence_weighting
        self.finalize_after_consensus = finalize_after_consensus
        
        # State storage: track_id -> VotingState
        self.states: Dict[int, VotingState] = {}
        
        logger.info(
            f"TemporalVoter initialized: window={self.window_size}, "
            f"min_votes={self.min_votes}, consensus={self.consensus_threshold*100:.0f}%"
        )
    
    def add_vote(
        self,
        track_id: int,
        ocr_text: str,
        confidence: float,
        frame_id: int
    ) -> Tuple[str, float, bool]:
        """
        Add an OCR result vote for a tracked plate.
        
        Args:
            track_id: Unique track identifier
            ocr_text: OCR result text
            confidence: OCR confidence score
            frame_id: Current frame number
        
        Returns:
            Tuple of (consensus_text, consensus_confidence, has_consensus)
        """
        # Initialize state if needed
        if track_id not in self.states:
            self.states[track_id] = VotingState()
        
        state = self.states[track_id]
        
        # Return finalized result if already decided
        if state.is_finalized and self.finalize_after_consensus:
            return (state.final_text, state.final_confidence, True)
        
        # Filter low-confidence results
        if confidence < self.min_confidence:
            # Still return current best if available
            if state.final_text:
                return (state.final_text, state.final_confidence, state.is_finalized)
            return ('', 0.0, False)
        
        # Skip empty or too short texts
        if not ocr_text or len(ocr_text) < 4:
            if state.final_text:
                return (state.final_text, state.final_confidence, state.is_finalized)
            return ('', 0.0, False)
        
        # Normalize text (uppercase, no spaces)
        ocr_text = ocr_text.upper().replace(' ', '').replace('-', '')
        
        # Add to history
        state.ocr_history.append((ocr_text, confidence, frame_id))
        
        # Trim history to window size
        while len(state.ocr_history) > self.window_size:
            state.ocr_history.pop(0)
        
        # Update vote counts
        vote_weight = confidence if self.use_confidence_weighting else 1.0
        state.vote_counts[ocr_text] += vote_weight
        
        # Update character-level votes
        for i, char in enumerate(ocr_text):
            state.char_votes[i][char] += vote_weight
        
        # Calculate consensus
        return self._calculate_consensus(track_id, frame_id)
    
    def _calculate_consensus(
        self,
        track_id: int,
        frame_id: int
    ) -> Tuple[str, float, bool]:
        """
        Calculate current consensus from accumulated votes.
        
        Uses both string-level and character-level voting to find
        the most likely correct plate text.
        
        Args:
            track_id: Track identifier
            frame_id: Current frame number
        
        Returns:
            Tuple of (consensus_text, consensus_confidence, has_consensus)
        """
        state = self.states[track_id]
        
        if len(state.ocr_history) < self.min_votes:
            # Not enough votes yet
            if state.vote_counts:
                # Return best guess so far
                best_text = state.vote_counts.most_common(1)[0][0]
                return (best_text, 0.3, False)
            return ('', 0.0, False)
        
        # ====== String-Level Voting ======
        total_weight = sum(state.vote_counts.values())
        if total_weight == 0:
            return ('', 0.0, False)
        
        # Get top candidates
        top_candidates = state.vote_counts.most_common(3)
        best_text, best_weight = top_candidates[0]
        
        # Calculate consensus percentage
        consensus_pct = best_weight / total_weight
        
        # Check if we have strong string-level consensus
        if consensus_pct >= self.consensus_threshold:
            avg_confidence = self._calculate_avg_confidence(state, best_text)
            
            state.final_text = best_text
            state.final_confidence = avg_confidence
            
            if self.finalize_after_consensus:
                state.is_finalized = True
                state.finalized_at_frame = frame_id
                logger.info(
                    f"Track {track_id} finalized: '{best_text}' "
                    f"(conf={avg_confidence:.2f}, votes={consensus_pct*100:.0f}%)"
                )
            
            return (best_text, avg_confidence, True)
        
        # ====== Character-Level Voting (for partial matches) ======
        char_consensus = self._character_level_consensus(state)
        
        if char_consensus:
            char_confidence = self._calculate_char_confidence(state, char_consensus)
            
            # Check if character consensus is better than string consensus
            if len(char_consensus) >= 6:  # Minimum plate length
                state.final_text = char_consensus
                state.final_confidence = char_confidence
                return (char_consensus, char_confidence, False)
        
        # Return best string candidate (not yet consensus)
        avg_confidence = self._calculate_avg_confidence(state, best_text)
        state.final_text = best_text
        state.final_confidence = avg_confidence
        
        return (best_text, avg_confidence, False)
    
    def _character_level_consensus(self, state: VotingState) -> str:
        """
        Build consensus string from per-character votes.
        
        Args:
            state: Voting state
        
        Returns:
            str: Consensus string from character voting
        """
        if not state.char_votes:
            return ''
        
        # Determine most common length
        lengths = [len(text) for text, _, _ in state.ocr_history]
        if not lengths:
            return ''
        
        most_common_length = Counter(lengths).most_common(1)[0][0]
        
        # Build character consensus
        result = []
        for i in range(most_common_length):
            if i in state.char_votes and state.char_votes[i]:
                best_char = state.char_votes[i].most_common(1)[0][0]
                result.append(best_char)
        
        return ''.join(result)
    
    def _calculate_avg_confidence(self, state: VotingState, text: str) -> float:
        """
        Calculate average confidence for a specific text.
        
        Args:
            state: Voting state
            text: Text to calculate confidence for
        
        Returns:
            float: Average confidence score
        """
        confidences = [conf for t, conf, _ in state.ocr_history if t == text]
        if not confidences:
            return 0.5
        return sum(confidences) / len(confidences)
    
    def _calculate_char_confidence(self, state: VotingState, text: str) -> float:
        """
        Calculate confidence based on character voting consistency.
        
        Args:
            state: Voting state
            text: Text to calculate confidence for
        
        Returns:
            float: Character-based confidence score
        """
        if not text or not state.char_votes:
            return 0.0
        
        total_confidence = 0.0
        for i, char in enumerate(text):
            if i in state.char_votes:
                total_votes = sum(state.char_votes[i].values())
                char_votes = state.char_votes[i].get(char, 0)
                if total_votes > 0:
                    total_confidence += char_votes / total_votes
        
        return total_confidence / len(text) if text else 0.0
    
    def get_current_consensus(self, track_id: int) -> Tuple[str, float, bool]:
        """
        Get current consensus for a track without adding votes.
        
        Args:
            track_id: Track identifier
        
        Returns:
            Tuple of (text, confidence, is_finalized)
        """
        if track_id not in self.states:
            return ('', 0.0, False)
        
        state = self.states[track_id]
        return (state.final_text, state.final_confidence, state.is_finalized)
    
    def get_voting_stats(self, track_id: int) -> Optional[Dict[str, Any]]:
        """
        Get voting statistics for a track.
        
        Args:
            track_id: Track identifier
        
        Returns:
            Dictionary with voting statistics or None
        """
        if track_id not in self.states:
            return None
        
        state = self.states[track_id]
        
        top_candidates = state.vote_counts.most_common(5)
        total_votes = sum(state.vote_counts.values())
        
        return {
            'history_length': len(state.ocr_history),
            'unique_texts': len(state.vote_counts),
            'total_vote_weight': total_votes,
            'top_candidates': [
                {
                    'text': text,
                    'weight': weight,
                    'percentage': weight / total_votes * 100 if total_votes > 0 else 0
                }
                for text, weight in top_candidates
            ],
            'final_text': state.final_text,
            'final_confidence': state.final_confidence,
            'is_finalized': state.is_finalized
        }
    
    def remove_track(self, track_id: int):
        """Remove a track from the voter."""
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
        """Reset all voting states."""
        self.states.clear()
    
    def reset_track(self, track_id: int):
        """Reset voting state for a specific track."""
        if track_id in self.states:
            self.states[track_id] = VotingState()


class EditDistanceVoter(TemporalVoter):
    """
    Enhanced voter using edit distance for fuzzy matching.
    
    Groups similar OCR results together using Levenshtein distance,
    which helps when OCR produces slightly different outputs for
    the same plate (e.g., "ABC1234" vs "ABC1234" vs "ABC12B4").
    """
    
    def __init__(self, max_edit_distance: int = 1, **kwargs):
        """
        Initialize edit distance voter.
        
        Args:
            max_edit_distance: Maximum edit distance to consider same (default: 1)
            **kwargs: Additional arguments for TemporalVoter
        """
        super().__init__(**kwargs)
        self.max_edit_distance = max_edit_distance
    
    @staticmethod
    def levenshtein_distance(s1: str, s2: str) -> int:
        """
        Calculate Levenshtein (edit) distance between two strings.
        
        Args:
            s1: First string
            s2: Second string
        
        Returns:
            int: Edit distance
        """
        if len(s1) < len(s2):
            return EditDistanceVoter.levenshtein_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def _find_canonical_form(self, state: VotingState, text: str) -> str:
        """
        Find the canonical (most common similar) form of a text.
        
        Args:
            state: Voting state
            text: Text to find canonical form for
        
        Returns:
            str: Canonical form or original text
        """
        if not state.vote_counts:
            return text
        
        # Find all texts within edit distance
        similar_texts = []
        for existing_text in state.vote_counts.keys():
            if self.levenshtein_distance(text, existing_text) <= self.max_edit_distance:
                similar_texts.append(existing_text)
        
        if not similar_texts:
            return text
        
        # Return the one with highest vote count
        best_text = max(similar_texts, key=lambda t: state.vote_counts[t])
        return best_text
    
    def add_vote(
        self,
        track_id: int,
        ocr_text: str,
        confidence: float,
        frame_id: int
    ) -> Tuple[str, float, bool]:
        """
        Add vote with fuzzy matching support.
        
        Similar texts (within edit distance) are grouped together
        for voting purposes.
        """
        # Initialize state if needed
        if track_id not in self.states:
            self.states[track_id] = VotingState()
        
        state = self.states[track_id]
        
        # Return finalized result if already decided
        if state.is_finalized and self.finalize_after_consensus:
            return (state.final_text, state.final_confidence, True)
        
        # Filter low-confidence results
        if confidence < self.min_confidence or not ocr_text or len(ocr_text) < 4:
            if state.final_text:
                return (state.final_text, state.final_confidence, state.is_finalized)
            return ('', 0.0, False)
        
        # Normalize text
        ocr_text = ocr_text.upper().replace(' ', '').replace('-', '')
        
        # Find canonical form (fuzzy match existing entries)
        canonical = self._find_canonical_form(state, ocr_text)
        
        # Add to history (with original text for reference)
        state.ocr_history.append((ocr_text, confidence, frame_id))
        
        # Trim history
        while len(state.ocr_history) > self.window_size:
            state.ocr_history.pop(0)
        
        # Vote for canonical form
        vote_weight = confidence if self.use_confidence_weighting else 1.0
        state.vote_counts[canonical] += vote_weight
        
        # Update character-level votes (use original text)
        for i, char in enumerate(ocr_text):
            state.char_votes[i][char] += vote_weight
        
        return self._calculate_consensus(track_id, frame_id)
