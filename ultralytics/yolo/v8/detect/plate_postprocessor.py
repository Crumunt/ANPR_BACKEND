"""
License Plate Post-Processor Module

Applies domain-specific constraints and format rules to OCR output
to improve accuracy and correct common OCR errors.

Key Features:
- Character confusion correction (0↔O, 1↔I, etc.)
- Position-based character type enforcement
- Regex-based format validation
- Philippine plate format support
- Configurable rule sets for different regions

Usage:
    processor = PlatePostProcessor(region='PH')
    corrected_text, is_valid = processor.process(raw_ocr_text)
"""

import re
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


# ============================================================
# Character Confusion Maps
# ============================================================

# Common OCR character confusions
# Format: {confused_char: correct_char}
LETTER_TO_DIGIT = {
    'O': '0',  # Letter O → Digit 0
    'I': '1',  # Letter I → Digit 1
    'L': '1',  # Letter L → Digit 1 (in some fonts)
    'Z': '2',  # Letter Z → Digit 2
    'E': '3',  # Letter E → Digit 3 (rare)
    'A': '4',  # Letter A → Digit 4 (rare)
    'S': '5',  # Letter S → Digit 5
    'G': '6',  # Letter G → Digit 6
    'T': '7',  # Letter T → Digit 7 (rare)
    'B': '8',  # Letter B → Digit 8
    'Q': '9',  # Letter Q → Digit 9 (rare)
}

DIGIT_TO_LETTER = {
    '0': 'O',  # Digit 0 → Letter O
    '1': 'I',  # Digit 1 → Letter I
    '2': 'Z',  # Digit 2 → Letter Z
    '3': 'E',  # Digit 3 → Letter E (rare)
    '4': 'A',  # Digit 4 → Letter A
    '5': 'S',  # Digit 5 → Letter S
    '6': 'G',  # Digit 6 → Letter G
    '7': 'T',  # Digit 7 → Letter T (rare)
    '8': 'B',  # Digit 8 → Letter B
    '9': 'Q',  # Digit 9 → Letter Q (rare)
}

# High-confidence confusion corrections (very common mistakes)
HIGH_CONFIDENCE_CORRECTIONS = {
    # Very common OCR errors
    ('O', 'digit'): '0',
    ('0', 'letter'): 'O',
    ('I', 'digit'): '1',
    ('1', 'letter'): 'I',
    ('S', 'digit'): '5',
    ('5', 'letter'): 'S',
    ('B', 'digit'): '8',
    ('8', 'letter'): 'B',
    ('G', 'digit'): '6',
    ('6', 'letter'): 'G',
}


# ============================================================
# Regional Plate Format Definitions
# ============================================================

@dataclass
class PlateFormat:
    """
    Definition of a license plate format.
    
    Attributes:
        name: Format name (e.g., "PH_STANDARD")
        pattern: Regex pattern for validation
        positions: List of expected character types per position
                   'L' = Letter only, 'D' = Digit only, 'X' = Any
        description: Human-readable description
        min_length: Minimum plate length
        max_length: Maximum plate length
    """
    name: str
    pattern: str
    positions: List[str]
    description: str
    min_length: int = 6
    max_length: int = 8
    
    def validate(self, text: str) -> bool:
        """Check if text matches this format."""
        return bool(re.match(self.pattern, text))


# Philippine plate formats
PH_PLATE_FORMATS = [
    PlateFormat(
        name="PH_STANDARD_7",
        pattern=r'^[A-Z]{3}[0-9]{4}$',
        positions=['L', 'L', 'L', 'D', 'D', 'D', 'D'],
        description="Standard PH plate: ABC1234",
        min_length=7,
        max_length=7
    ),
    PlateFormat(
        name="PH_STANDARD_6",
        pattern=r'^[A-Z]{3}[0-9]{3}$',
        positions=['L', 'L', 'L', 'D', 'D', 'D'],
        description="Standard PH plate (short): ABC123",
        min_length=6,
        max_length=6
    ),
    PlateFormat(
        name="PH_OLD_6",
        pattern=r'^[A-Z]{2}[0-9]{4}$',
        positions=['L', 'L', 'D', 'D', 'D', 'D'],
        description="Old PH plate: AB1234",
        min_length=6,
        max_length=6
    ),
    PlateFormat(
        name="PH_MOTORCYCLE",
        pattern=r'^[A-Z]{2}[0-9]{4,5}$',
        positions=['L', 'L', 'D', 'D', 'D', 'D', 'D'],
        description="PH Motorcycle plate: AB12345",
        min_length=6,
        max_length=7
    ),
    PlateFormat(
        name="PH_PROTOCOL",
        pattern=r'^[0-9]{1,4}$',
        positions=['D', 'D', 'D', 'D'],
        description="PH Protocol plate: 1234",
        min_length=1,
        max_length=4
    ),
]

# Generic formats for unknown regions
GENERIC_FORMATS = [
    PlateFormat(
        name="GENERIC_ALPHANUM",
        pattern=r'^[A-Z0-9]{4,10}$',
        positions=['X'] * 10,
        description="Generic alphanumeric plate",
        min_length=4,
        max_length=10
    ),
]


# ============================================================
# Post-Processor Implementation
# ============================================================

class PlatePostProcessor:
    """
    Post-processor for license plate OCR results.
    
    Applies domain-specific rules to correct OCR errors and
    validate plate text against known formats.
    
    Features:
    1. Character confusion correction based on position
    2. Format validation using regex patterns
    3. Position-based character type enforcement
    4. Confidence-aware correction
    
    Attributes:
        region: Region code (e.g., 'PH' for Philippines)
        formats: List of valid plate formats for region
        enable_correction: Enable character correction
        strict_validation: Require exact format match
    """
    
    def __init__(
        self,
        region: str = 'PH',
        enable_correction: bool = True,
        strict_validation: bool = False,
        custom_formats: List[PlateFormat] = None
    ):
        """
        Initialize the post-processor.
        
        Args:
            region: Region code for plate format selection
            enable_correction: Enable automatic character correction
            strict_validation: Require exact format match
            custom_formats: Additional custom plate formats
        """
        self.region = region.upper()
        self.enable_correction = enable_correction
        self.strict_validation = strict_validation
        
        # Select formats based on region
        self.formats = self._get_formats_for_region()
        
        # Add custom formats if provided
        if custom_formats:
            self.formats.extend(custom_formats)
        
        logger.info(
            f"PlatePostProcessor initialized: region={self.region}, "
            f"formats={len(self.formats)}, correction={enable_correction}"
        )
    
    def _get_formats_for_region(self) -> List[PlateFormat]:
        """Get plate formats for the configured region."""
        if self.region == 'PH':
            return PH_PLATE_FORMATS.copy()
        else:
            # Return generic formats for unknown regions
            return GENERIC_FORMATS.copy()
    
    def process(
        self,
        text: str,
        confidence: float = 1.0
    ) -> Tuple[str, bool, Optional[str]]:
        """
        Process and validate OCR text.
        
        Args:
            text: Raw OCR text
            confidence: OCR confidence score
        
        Returns:
            Tuple of (corrected_text, is_valid, format_name)
        """
        if not text:
            return ('', False, None)
        
        # Normalize text
        normalized = self._normalize(text)
        
        if len(normalized) < 4:
            return (normalized, False, None)
        
        # Try to match against known formats
        for fmt in self.formats:
            if len(normalized) < fmt.min_length or len(normalized) > fmt.max_length:
                continue
            
            # Check if already valid
            if fmt.validate(normalized):
                return (normalized, True, fmt.name)
            
            # Try to correct based on format
            if self.enable_correction:
                corrected = self._correct_for_format(normalized, fmt)
                if fmt.validate(corrected):
                    logger.debug(f"Corrected '{normalized}' → '{corrected}' using {fmt.name}")
                    return (corrected, True, fmt.name)
        
        # No format matched - try generic correction
        if self.enable_correction:
            corrected = self._apply_generic_corrections(normalized)
        else:
            corrected = normalized
        
        # Check if any format now matches
        for fmt in self.formats:
            if fmt.validate(corrected):
                return (corrected, True, fmt.name)
        
        # No valid format found
        if self.strict_validation:
            return (corrected, False, None)
        else:
            # Return corrected text even if no format matches
            return (corrected, len(corrected) >= 6, None)
    
    def _normalize(self, text: str) -> str:
        """
        Normalize OCR text.
        
        - Convert to uppercase
        - Remove spaces, hyphens, and special characters
        - Keep only alphanumeric characters
        """
        text = text.upper().strip()
        # Remove common separators
        text = text.replace('-', '').replace(' ', '').replace('.', '')
        # Keep only alphanumeric
        text = ''.join(c for c in text if c.isalnum())
        return text
    
    def _correct_for_format(self, text: str, fmt: PlateFormat) -> str:
        """
        Correct text based on expected format positions.
        
        Args:
            text: Normalized text
            fmt: Target plate format
        
        Returns:
            str: Corrected text
        """
        if len(text) != len(fmt.positions):
            # Length mismatch - try padding or truncation
            if len(text) > len(fmt.positions):
                text = text[:len(fmt.positions)]
            else:
                return text  # Can't correct if too short
        
        result = []
        for i, (char, expected_type) in enumerate(zip(text, fmt.positions)):
            if expected_type == 'L':
                # Should be a letter
                if char.isdigit():
                    # Convert digit to letter
                    corrected = DIGIT_TO_LETTER.get(char, char)
                    result.append(corrected)
                else:
                    result.append(char)
            elif expected_type == 'D':
                # Should be a digit
                if char.isalpha():
                    # Convert letter to digit
                    corrected = LETTER_TO_DIGIT.get(char, char)
                    result.append(corrected)
                else:
                    result.append(char)
            else:
                # X = any character, keep as is
                result.append(char)
        
        return ''.join(result)
    
    def _apply_generic_corrections(self, text: str) -> str:
        """
        Apply generic corrections without format-specific rules.
        
        Uses context (surrounding characters) to guess corrections.
        """
        if len(text) < 4:
            return text
        
        result = list(text)
        
        # Detect likely structure (letters first, then digits)
        # Common patterns: LLL-DDDD, LL-DDDD, etc.
        
        # Find transition point (where letters end and digits begin)
        transition = -1
        for i in range(1, len(text)):
            prev_is_likely_letter = text[i-1].isalpha() or text[i-1] in 'OIZBSG'
            curr_is_likely_digit = text[i].isdigit() or text[i] in 'OIZBSG'
            
            if prev_is_likely_letter and curr_is_likely_digit:
                if i >= 2:  # Need at least 2 letters
                    transition = i
                    break
        
        if transition > 0:
            # Correct characters before transition to letters
            for i in range(transition):
                if result[i].isdigit():
                    result[i] = DIGIT_TO_LETTER.get(result[i], result[i])
            
            # Correct characters after transition to digits
            for i in range(transition, len(result)):
                if result[i].isalpha():
                    result[i] = LETTER_TO_DIGIT.get(result[i], result[i])
        
        return ''.join(result)
    
    def correct_character(
        self,
        char: str,
        expected_type: str
    ) -> str:
        """
        Correct a single character based on expected type.
        
        Args:
            char: Character to correct
            expected_type: 'L' for letter, 'D' for digit, 'X' for any
        
        Returns:
            str: Corrected character
        """
        if expected_type == 'L' and char.isdigit():
            return DIGIT_TO_LETTER.get(char, char)
        elif expected_type == 'D' and char.isalpha():
            return LETTER_TO_DIGIT.get(char, char)
        return char
    
    def validate(self, text: str) -> Tuple[bool, Optional[str]]:
        """
        Check if text matches any known format.
        
        Args:
            text: Text to validate
        
        Returns:
            Tuple of (is_valid, format_name)
        """
        normalized = self._normalize(text)
        
        for fmt in self.formats:
            if fmt.validate(normalized):
                return (True, fmt.name)
        
        return (False, None)
    
    def format_for_display(self, text: str) -> str:
        """
        Format plate text for display (add hyphen).
        
        Args:
            text: Raw plate text
        
        Returns:
            str: Formatted plate text (e.g., "ABC-1234")
        """
        normalized = self._normalize(text)
        
        # Try to match format and add hyphen
        for fmt in self.formats:
            if fmt.validate(normalized):
                # Find transition point
                for i, pos in enumerate(fmt.positions):
                    if i > 0 and fmt.positions[i-1] == 'L' and pos == 'D':
                        return f"{normalized[:i]}-{normalized[i:]}"
        
        # No format matched - return as-is
        return normalized
    
    def get_format_info(self) -> List[Dict]:
        """Get information about configured formats."""
        return [
            {
                'name': fmt.name,
                'pattern': fmt.pattern,
                'description': fmt.description,
                'min_length': fmt.min_length,
                'max_length': fmt.max_length
            }
            for fmt in self.formats
        ]


class ContextAwareCorrector:
    """
    Context-aware OCR correction using character n-grams.
    
    Uses statistics about common character sequences in license
    plates to make more intelligent correction decisions.
    """
    
    # Common letter sequences in plates (for context)
    COMMON_LETTER_PAIRS = {
        'AB', 'AC', 'AD', 'BA', 'BC', 'CA', 'CB', 'CD',
        'DA', 'DB', 'DC', 'EA', 'EB', 'EC', 'FA', 'FB',
        'GA', 'GB', 'GC', 'HA', 'HB', 'JA', 'JB', 'KA',
        'LA', 'LB', 'MA', 'MB', 'NA', 'NB', 'NC', 'PA',
        'PB', 'RA', 'RB', 'SA', 'SB', 'TA', 'TB', 'UA',
        'VA', 'WA', 'WB', 'XA', 'XB', 'ZA', 'ZB',
    }
    
    # Unlikely letter sequences (often OCR errors)
    UNLIKELY_SEQUENCES = {
        'II', 'LL', 'OO', '00', '11', 'IO', 'OI', 'IL', 'LI',
    }
    
    def __init__(self):
        """Initialize the context-aware corrector."""
        pass
    
    def correct(self, text: str) -> str:
        """
        Apply context-aware corrections.
        
        Args:
            text: Text to correct
        
        Returns:
            str: Corrected text
        """
        if len(text) < 3:
            return text
        
        result = list(text)
        
        # Check for unlikely sequences and correct
        for i in range(len(result) - 1):
            pair = result[i] + result[i+1]
            
            if pair in self.UNLIKELY_SEQUENCES:
                # Try to correct based on context
                if i == 0:
                    # At start - likely letters
                    if result[i] == '0':
                        result[i] = 'O'
                    if result[i+1] == '0':
                        result[i+1] = 'O'
                elif i >= len(result) - 3:
                    # Near end - likely digits
                    if result[i] == 'O':
                        result[i] = '0'
                    if result[i+1] == 'O':
                        result[i+1] = '0'
        
        return ''.join(result)
