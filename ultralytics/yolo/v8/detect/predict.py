# Ultralytics YOLO 🚀, GPL-3.0 license
"""
License Plate Detection and Recognition Predictor

This module provides a robust, CPU-compatible license plate detection and OCR pipeline
using YOLOv8 for detection and PaddleOCR for text recognition.

Key Features:
- Fully compatible with CPU-only environments (no CUDA dependency)
- Graceful handling of GPU availability
- Angle classification for rotated/angled plates
- Clean, modular code structure
- Production-ready error handling

Usage:
    python predict.py model='best.pt' source='demo.mp4'
"""

import hydra
import torch
import cv2
import numpy as np
import re
import json
import logging
import threading
import queue
from datetime import datetime, timedelta
from pathlib import Path
from typing import Tuple, Optional, Any, Union, Dict, List

from ultralytics.yolo.engine.predictor import BasePredictor
from ultralytics.yolo.utils import DEFAULT_CONFIG, ROOT, ops
from ultralytics.yolo.utils.checks import check_imgsz
from ultralytics.yolo.utils.plotting import Annotator, colors, save_one_box

# Import ALPR stabilization pipeline components
from ultralytics.yolo.v8.detect.alpr_pipeline import (
    ALPRPipeline, ALPRPipelineFactory, PipelineConfig, PlateResult
)
from ultralytics.yolo.v8.detect.plate_tracker import PlateTracker, TrackedPlate
from ultralytics.yolo.v8.detect.bbox_smoother import AdaptiveBBoxSmoother
from ultralytics.yolo.v8.detect.temporal_voting import EditDistanceVoter
from ultralytics.yolo.v8.detect.plate_postprocessor import PlatePostProcessor

# Configure logging
logger = logging.getLogger(__name__)

# OCR log file path (will be created in the output directory)
OCR_LOG_FILENAME = "ocr_results.txt"

# Character whitelisting constants for Philippine license plates
PLATE_WHITELIST_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
PLATE_MIN_LENGTH = 4
PLATE_MAX_LENGTH = 10

# OCR Quality thresholds
MIN_PLATE_AREA = 2000  # Minimum plate area in pixels
MIN_ASPECT_RATIO = 2.0  # Minimum width/height ratio for valid plates
BLUR_THRESHOLD = 80  # Laplacian variance threshold (lowered for moving vehicles in gate pass lane)
TARGET_HEIGHT = 150  # Target height for plate image (128-192 range optimal)
MIN_HEIGHT_FOR_UPSCALE = 100  # Upscale if height below this
CROP_PADDING = 15  # Padding around detection box

# ROI extraction bounds (to exclude stickers/borders)
ROI_VERTICAL_START = 0.10  # Start at 10% from top
ROI_VERTICAL_END = 0.85  # End at 85% from top (expanded for better character capture)
ROI_HORIZONTAL_START = 0.05  # Start at 5% from left
ROI_HORIZONTAL_END = 0.95  # End at 95% from right

# ALPR Pipeline Configuration (Stabilization System)
ALPR_PIPELINE_ENABLED = True  # Enable the full stabilization pipeline
ALPR_REGION = 'PH'  # Region code for plate format validation
ALPR_VOTING_WINDOW = 15  # Frames for temporal voting
ALPR_MIN_VOTES = 5  # Minimum votes for consensus
ALPR_CONSENSUS_THRESHOLD = 0.5  # Percentage needed for consensus
ALPR_SMOOTHING_ALPHA = 0.7  # Bounding box smoothing factor (0.0-1.0)
ALPR_BBOX_PADDING = 0.08  # Padding percentage for bounding boxes

# Character mapping for common OCR errors (embossed plate artifacts)
# NOTE: Only applied in numeric context to avoid corrupting valid letters
CHARACTER_MAPPING = {
    # 'Y': 'X',  # REMOVED: Philippine plates can have valid Y characters
    'O': '0',  # Letter O often confused with zero (in numeric context)
    'I': '1',  # Letter I often confused with one (in numeric context)
    'S': '5',  # S sometimes confused with 5 (in numeric context)
    'B': '8',  # B sometimes confused with 8 (in numeric context)
    'G': '6',  # G sometimes confused with 6 (in numeric context)
}

# Noise text patterns to filter out (registration stickers, province text)
NOISE_PATTERNS = [
    r'20\d{2}',  # Year patterns like 2013, 2024 (embedded in text)
    r'LTO',
    r'REPUBLIKA',
    r'PILIPINAS',
    r'PHILIPPINES',
    r'REGISTRATION',
    r'VALID',
    r'UNTIL',
    r'MOTOR',
    r'VEHICLE',
    r'OFFICE',
    r'REGION',
    r'NCR',
    r'CAR',
    r'TRUCK',
    r'MC',
    r'REG',
]


def clean_plate_text(text: str) -> Tuple[str, bool]:
    """
    Apply character whitelisting to OCR output for Philippine license plates.
    
    Whitelisting rules:
    - Only uppercase letters (A-Z) and digits (0-9) are allowed
    - All other characters (symbols, lowercase, spaces) are removed
    - Result is converted to uppercase
    - If result is too short (<4) or too long (>10), marked as invalid
    
    Args:
        text: Raw OCR text to clean and validate.
    
    Returns:
        tuple[str, bool]: (cleaned_text, is_valid)
            - cleaned_text: Whitelisted text or "UNREADABLE" if invalid
            - is_valid: True if text meets length requirements
    
    Examples:
        >>> clean_plate_text("A8C-12$4")
        ("A8C124", True)
        >>> clean_plate_text("ab")
        ("UNREADABLE", False)
    """
    if not text:
        return ("UNREADABLE", False)
    
    # Convert to uppercase first
    text = text.upper()
    
    # Apply whitelist: keep only A-Z and 0-9
    # Remove all symbols, spaces, and invalid characters
    cleaned = "".join(char for char in text if char in PLATE_WHITELIST_CHARS)
    
    # Validate length requirements
    if len(cleaned) < PLATE_MIN_LENGTH or len(cleaned) > PLATE_MAX_LENGTH:
        return ("UNREADABLE", False)
    
    return (cleaned, True)


def log_ocr_result(
    log_file_path: Path,
    bbox: List[float],
    raw_ocr: str,
    clean_ocr: str,
    confidence: float,
    frame_index: int = None,
    timestamp: datetime = None
) -> None:
    """
    Log OCR result to terminal and append to text file.
    
    Logs both raw and cleaned OCR output along with bounding box
    coordinates and confidence score.
    
    Log format:
        [2026-01-17 14:32:10]
        BBox: x1=120, y1=340, x2=420, y2=390
        OCR_RAW: "A8C-12$4"
        OCR_CLEAN: "ABC124"
        CONF: 0.92
        -------------------------
    
    Args:
        log_file_path: Path to the log file (will be created if not exists).
        bbox: Bounding box coordinates [x1, y1, x2, y2].
        raw_ocr: Raw OCR output before whitelisting.
        clean_ocr: Cleaned/whitelisted OCR output.
        confidence: OCR confidence score (0.0-1.0).
        frame_index: Frame number (for video sources).
        timestamp: Detection timestamp (uses current time if None).
    """
    if timestamp is None:
        timestamp = datetime.now()
    
    # Format bounding box coordinates
    x1, y1, x2, y2 = [int(coord) for coord in bbox]
    
    # Build log entry
    log_lines = [
        f"[{timestamp.strftime('%Y-%m-%d %H:%M:%S')}]",
    ]
    
    if frame_index is not None:
        log_lines.append(f"Frame: {frame_index}")
    
    log_lines.extend([
        f"BBox: x1={x1}, y1={y1}, x2={x2}, y2={y2}",
        f'OCR_RAW: "{raw_ocr}"',
        f'OCR_CLEAN: "{clean_ocr}"',
        f"CONF: {confidence:.2f}",
        "-------------------------"
    ])
    
    log_entry = "\n".join(log_lines) + "\n"
    
    # Print to terminal (stdout)
    print(log_entry)
    
    # Append to log file (create if not exists)
    try:
        with open(log_file_path, 'a', encoding='utf-8') as f:
            f.write(log_entry)
    except Exception as e:
        logger.error(f"Failed to write OCR log: {e}")


def get_device_for_ocr() -> bool:
    """
    Determine whether to use GPU for OCR based on availability.
    
    Returns:
        bool: True if CUDA is available and should be used, False otherwise.
    """
    if torch.cuda.is_available():
        logger.info("CUDA available - EasyOCR will use GPU")
        return True
    else:
        logger.info("CUDA not available - EasyOCR will use CPU")
        return False


def initialize_ocr_reader():
    """
    Initialize EasyOCR reader with proper device configuration.
    
    Configuration:
        - ['en']: English language recognition
        - gpu: Auto-detected based on CUDA availability
    
    EasyOCR is often more reliable for license plate recognition
    compared to PaddleOCR, especially for alphanumeric text.
    
    Returns:
        easyocr.Reader: Configured OCR reader instance.
    """
    import easyocr
    use_gpu = get_device_for_ocr()
    logger.info(f"Initializing EasyOCR (GPU: {use_gpu})")
    reader = easyocr.Reader(
        ['en'],
        gpu=use_gpu,
        verbose=False
    )
    logger.info("EasyOCR initialized successfully")
    return reader


# Lazy initialization of OCR reader to avoid import-time GPU checks
_ocr_reader: Optional[Any] = None
_ocr_reader_lock = threading.Lock()


def get_ocr_reader():
    """
    Get or initialize the OCR reader singleton (thread-safe).
    
    Uses lazy initialization to avoid import-time GPU checks.
    The reader is cached globally for reuse across multiple calls.
    Thread-safe implementation using double-checked locking pattern.
    
    Returns:
        easyocr.Reader: The initialized OCR reader.
    """
    global _ocr_reader
    
    # Fast path - reader already initialized
    if _ocr_reader is not None:
        return _ocr_reader
    
    # Slow path - need to initialize (thread-safe)
    with _ocr_reader_lock:
        # Double-check inside lock (another thread might have initialized it)
        if _ocr_reader is None:
            _ocr_reader = initialize_ocr_reader()
    
    return _ocr_reader


def extract_plate_roi(img: np.ndarray) -> np.ndarray:
    """
    Extract the main plate text region, excluding stickers and borders.
    
    Crops to the central region where actual plate text is located,
    excluding registration stickers (top), LTO text, and border elements.
    
    ROI bounds:
    - Vertical: 15% to 65% (excludes top stickers and bottom border)
    - Horizontal: 5% to 95% (excludes left/right borders)
    
    Args:
        img: Input plate image (BGR or grayscale).
    
    Returns:
        np.ndarray: Cropped ROI containing main plate text.
    """
    h, w = img.shape[:2]
    
    # Calculate ROI bounds
    y_start = int(h * ROI_VERTICAL_START)
    y_end = int(h * ROI_VERTICAL_END)
    x_start = int(w * ROI_HORIZONTAL_START)
    x_end = int(w * ROI_HORIZONTAL_END)
    
    # Ensure minimum dimensions
    if y_end - y_start < 20:
        y_start = 0
        y_end = h
    if x_end - x_start < 40:
        x_start = 0
        x_end = w
    
    # Extract ROI
    roi = img[y_start:y_end, x_start:x_end]
    
    return roi


def enforce_minimum_resolution(img: np.ndarray) -> np.ndarray:
    """
    Upscale image if height is below minimum threshold.
    
    Small plate crops lose character detail. This ensures minimum
    resolution before other preprocessing steps.
    
    Args:
        img: Input image.
    
    Returns:
        np.ndarray: Image with enforced minimum resolution.
    """
    h, w = img.shape[:2]
    
    if h < MIN_HEIGHT_FOR_UPSCALE:
        # Calculate scale to reach target height
        scale = TARGET_HEIGHT / h
        new_width = int(w * scale)
        new_height = TARGET_HEIGHT
        
        img = cv2.resize(
            img,
            (new_width, new_height),
            interpolation=cv2.INTER_CUBIC
        )
    
    return img


def apply_character_mapping(text: str) -> str:
    """
    Apply character mapping to fix common OCR errors.
    
    Maps commonly confused characters based on context and
    known embossed plate artifacts.
    
    Args:
        text: OCR output text.
    
    Returns:
        str: Text with character mappings applied.
    """
    # Only apply certain mappings in numeric context
    result = []
    for i, char in enumerate(text):
        # Check if we're in a likely numeric section (surrounded by digits)
        is_numeric_context = False
        if i > 0 and i < len(text) - 1:
            prev_is_digit = text[i-1].isdigit()
            next_is_digit = text[i+1].isdigit()
            is_numeric_context = prev_is_digit or next_is_digit
        
        # Apply mapping only for certain characters in numeric context
        # This prevents corrupting valid letters in the plate prefix
        if is_numeric_context and char in CHARACTER_MAPPING:
            result.append(CHARACTER_MAPPING.get(char, char))
        else:
            result.append(char)
    
    return ''.join(result)


def sanitize_ocr_output(text: str) -> str:
    """
    Remove noise text from OCR output.
    
    Filters out registration sticker text, LTO markings,
    province names, and other non-plate text.
    
    Args:
        text: Raw OCR output.
    
    Returns:
        str: Sanitized text with noise removed.
    """
    if not text:
        return ""
    
    result = text.upper()
    
    # Remove noise patterns
    for pattern in NOISE_PATTERNS:
        result = re.sub(pattern, '', result, flags=re.IGNORECASE)
    
    # Clean up extra spaces and non-alphanumeric
    result = re.sub(r'[^A-Z0-9]', '', result)
    
    return result.strip()


def check_plate_quality(img: np.ndarray) -> Tuple[bool, str]:
    """
    Check if plate image meets quality thresholds.
    
    Validates:
    - Minimum area
    - Aspect ratio (plates are typically wider than tall)
    - Blur detection using Laplacian variance
    
    Args:
        img: Plate image to check.
    
    Returns:
        Tuple[bool, str]: (is_valid, reason)
    """
    h, w = img.shape[:2]
    area = h * w
    
    # Check minimum area
    if area < MIN_PLATE_AREA:
        return False, f"Area too small: {area} < {MIN_PLATE_AREA}"
    
    # Check aspect ratio
    aspect_ratio = w / h if h > 0 else 0
    if aspect_ratio < MIN_ASPECT_RATIO:
        return False, f"Aspect ratio invalid: {aspect_ratio:.2f} < {MIN_ASPECT_RATIO}"
    
    # Check blur using Laplacian variance
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < BLUR_THRESHOLD:
        return False, f"Image too blurry: {laplacian_var:.2f} < {BLUR_THRESHOLD}"
    
    return True, "OK"


def preprocess_plate_image(
    img: np.ndarray,
    enable_upscale: bool = True,
    convert_grayscale: bool = False,
    enable_clahe: bool = False,
    enable_blur: bool = False,
    enable_sharpen: bool = True,
    enable_adaptive_threshold: bool = False,
    enable_roi_extraction: bool = True,
    min_width: int = 150,
    scale_factor: float = 2.0,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid_size: Tuple[int, int] = (8, 8),
    blur_kernel_size: int = 3,
    adaptive_block_size: int = 11,
    adaptive_c: int = 2
) -> np.ndarray:
    """
    Apply preprocessing to license plate image for improved OCR.
    
    NOTE: EasyOCR works best with COLOR images (BGR format).
    Grayscale conversion is disabled by default.
    
    Preprocessing pipeline:
    1. ROI extraction (excludes stickers/borders) - NEW
    2. Resolution enforcement (upscale if < 100px height) - NEW
    3. Image upscaling (critical for small plates)
    4. Optional: Sharpening for clearer characters
    5. Optional: Grayscale conversion (disabled by default)
    6. Optional: CLAHE contrast enhancement
    7. Optional: Gaussian blur for noise reduction
    8. Optional: Adaptive thresholding
    
    Args:
        img: Input BGR image (cropped plate region).
        enable_upscale: Upscale image to improve OCR accuracy.
        convert_grayscale: Convert to grayscale (disabled by default for EasyOCR).
        enable_clahe: Apply CLAHE contrast enhancement (requires grayscale).
        enable_blur: Apply Gaussian blur for noise reduction.
        enable_sharpen: Apply sharpening to make text clearer.
        enable_adaptive_threshold: Apply adaptive thresholding.
        enable_roi_extraction: Extract central ROI to exclude stickers/borders.
        min_width: Minimum width for upscaling (pixels).
        scale_factor: Scale factor for upscaling (2.0-3.0 recommended).
        clahe_clip_limit: CLAHE clip limit parameter.
        clahe_tile_grid_size: CLAHE tile grid size.
        blur_kernel_size: Gaussian blur kernel size (must be odd).
        adaptive_block_size: Adaptive threshold block size (must be odd).
        adaptive_c: Adaptive threshold constant.
    
    Returns:
        np.ndarray: Preprocessed image ready for OCR (BGR or grayscale).
    """
    processed = img.copy()
    
    # STEP 1: Extract ROI to exclude registration stickers and borders
    if enable_roi_extraction:
        processed = extract_plate_roi(processed)
        if processed.size == 0:
            processed = img.copy()  # Fallback to original if ROI extraction fails
    
    # STEP 2: Enforce minimum resolution before other processing
    processed = enforce_minimum_resolution(processed)
    
    # STEP 3: Upscale image for better character recognition
    if enable_upscale:
        h, w = processed.shape[:2]
        
        # Calculate scaling - ensure minimum width
        if w < min_width:
            scale = min_width / w
        else:
            scale = scale_factor
        
        # Apply upscaling with interpolation
        new_width = int(w * scale)
        new_height = int(h * scale)
        processed = cv2.resize(
            processed,
            (new_width, new_height),
            interpolation=cv2.INTER_CUBIC
        )
    
    # Apply sharpening to make text clearer
    if enable_sharpen:
        # Sharpening kernel
        sharpen_kernel = np.array([[-1, -1, -1],
                                   [-1,  9, -1],
                                   [-1, -1, -1]])
        processed = cv2.filter2D(processed, -1, sharpen_kernel)
    
    # Optional: Convert to grayscale (disabled by default for PaddleOCR)
    if convert_grayscale:
        if len(processed.shape) == 3:
            processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE for contrast enhancement (only on grayscale)
        if enable_clahe:
            clahe = cv2.createCLAHE(
                clipLimit=clahe_clip_limit,
                tileGridSize=clahe_tile_grid_size
            )
            processed = clahe.apply(processed)
    
    # Optional: Gaussian blur for noise reduction
    if enable_blur:
        if blur_kernel_size % 2 == 0:
            blur_kernel_size += 1
        processed = cv2.GaussianBlur(processed, (blur_kernel_size, blur_kernel_size), 0)
    
    # Optional: Adaptive thresholding (requires grayscale)
    if enable_adaptive_threshold and len(processed.shape) == 2:
        if adaptive_block_size % 2 == 0:
            adaptive_block_size += 1
        processed = cv2.adaptiveThreshold(
            processed,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            adaptive_block_size,
            adaptive_c
        )
    
    return processed


def validate_philippine_plate(text: str) -> Tuple[bool, str]:
    """
    Validate and format Philippine license plate text.
    
    Valid Philippine plate formats:
    - ABC-1234 (3 letters, hyphen, 4 numbers)
    - ABC-123 (3 letters, hyphen, 3 numbers)
    - AB-1234 (2 letters, hyphen, 4 numbers)
    - 1234-AB (4 numbers, hyphen, 2 letters)
    
    This function:
    1. Removes invalid characters (keeps only alphanumeric and hyphen)
    2. Converts to uppercase
    3. Auto-inserts hyphen if missing but format is valid
    4. Validates against Philippine plate patterns
    
    Args:
        text: Raw OCR text to validate and format.
    
    Returns:
        tuple[bool, str]: (is_valid, cleaned_text)
            - is_valid: True if text matches Philippine plate format
            - cleaned_text: Formatted and cleaned plate text
    
    Examples:
        >>> validate_philippine_plate("ABC1234")
        (True, "ABC-1234")
        >>> validate_philippine_plate("abc 123")
        (True, "ABC-123")
        >>> validate_philippine_plate("XYZ")
        (False, "XYZ")
    """
    if not text:
        return (False, "")
    
    # Remove whitespace and convert to uppercase
    cleaned = text.strip().upper()
    
    # Remove all characters except alphanumeric and hyphen
    cleaned = re.sub(r'[^A-Z0-9-]', '', cleaned)
    
    if not cleaned:
        return (False, "")
    
    # Define Philippine plate regex patterns
    # Pattern 1: ABC-1234 (3 letters, hyphen, 4 numbers)
    pattern1 = r'^[A-Z]{3}-[0-9]{4}$'
    # Pattern 2: ABC-123 (3 letters, hyphen, 3 numbers)
    pattern2 = r'^[A-Z]{3}-[0-9]{3}$'
    # Pattern 3: AB-1234 (2 letters, hyphen, 4 numbers)
    pattern3 = r'^[A-Z]{2}-[0-9]{4}$'
    # Pattern 4: 1234-AB (4 numbers, hyphen, 2 letters)
    pattern4 = r'^[0-9]{4}-[A-Z]{2}$'
    
    # Check if already in valid format
    if (re.match(pattern1, cleaned) or 
        re.match(pattern2, cleaned) or 
        re.match(pattern3, cleaned) or 
        re.match(pattern4, cleaned)):
        return (True, cleaned)
    
    # Try to auto-format by adding hyphen
    # Remove existing hyphens for reformatting
    no_hyphen = cleaned.replace('-', '')
    
    # Try Pattern 1: ABC1234 -> ABC-1234
    if re.match(r'^[A-Z]{3}[0-9]{4}$', no_hyphen):
        formatted = f"{no_hyphen[:3]}-{no_hyphen[3:]}"
        return (True, formatted)
    
    # Try Pattern 2: ABC123 -> ABC-123
    if re.match(r'^[A-Z]{3}[0-9]{3}$', no_hyphen):
        formatted = f"{no_hyphen[:3]}-{no_hyphen[3:]}"
        return (True, formatted)
    
    # Try Pattern 3: AB1234 -> AB-1234
    if re.match(r'^[A-Z]{2}[0-9]{4}$', no_hyphen):
        formatted = f"{no_hyphen[:2]}-{no_hyphen[2:]}"
        return (True, formatted)
    
    # Try Pattern 4: 1234AB -> 1234-AB
    if re.match(r'^[0-9]{4}[A-Z]{2}$', no_hyphen):
        formatted = f"{no_hyphen[:4]}-{no_hyphen[4:]}"
        return (True, formatted)
    
    # Not a valid Philippine plate format
    return (False, cleaned)


def ocr_image(
    img,
    coordinates: Union[Tuple[float, float, float, float], list],
    min_confidence: float = 0.3,
    enable_upscale: bool = True,
    enable_sharpen: bool = True,
    enable_blur: bool = False,
    has_ph_plates: bool = False,
    debug: bool = True,
    save_debug_images: bool = False,
    debug_dir: Path = None,
    debug_counter: int = 0
) -> str:
    """
    Perform OCR on a cropped region of the image using PaddleOCR.
    
    This function extracts the region defined by the bounding box coordinates,
    applies preprocessing, and performs OCR to extract text.
    
    Preprocessing pipeline:
    1. Image upscaling to minimum 150px width
    2. Sharpening for clearer text edges
    3. Keep as COLOR image (PaddleOCR works best with BGR)
    
    If has_ph_plates=True, applies Philippine plate validation and formatting.
    
    PaddleOCR output format (full mode): [[[bbox], (text, confidence)], ...]
    Where bbox is [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]
    
    Args:
        img: Input image in BGR format (numpy array).
        coordinates: Bounding box coordinates (x1, y1, x2, y2).
        min_confidence: Minimum confidence threshold (0.0-1.0). Default: 0.3
        enable_upscale: Upscale image for better OCR. Default: True
        enable_sharpen: Apply sharpening filter. Default: True
        enable_blur: Apply Gaussian blur. Default: False
        has_ph_plates: Apply Philippine plate validation. Default: False
        debug: Log raw OCR results for troubleshooting. Default: True
        save_debug_images: Save cropped and preprocessed images for debugging. Default: False
        debug_dir: Directory to save debug images. Required if save_debug_images is True.
        debug_counter: Counter for unique debug image filenames.
    
    Returns:
        str: Recognized text from the license plate, or empty string if none found
             or if no detection meets the minimum confidence threshold.
             For Philippine plates, returns formatted text (e.g., "ABC-1234").
    """
    try:
        # Extract coordinates and ensure they are integers
        x1, y1, x2, y2 = map(int, coordinates)
        
        # Validate coordinates
        if x1 >= x2 or y1 >= y2:
            logger.warning(f"Invalid coordinates: ({x1}, {y1}, {x2}, {y2})")
            return ""
        
        # Ensure coordinates are within image bounds with padding
        h, w = img.shape[:2]
        x1 = max(0, x1 - CROP_PADDING)
        y1 = max(0, y1 - CROP_PADDING)
        x2 = min(w, x2 + CROP_PADDING)
        y2 = min(h, y2 + CROP_PADDING)
        
        # Crop the license plate region
        cropped = img[y1:y2, x1:x2]
        
        # Check plate quality before processing
        is_quality_ok, quality_reason = check_plate_quality(cropped)
        if not is_quality_ok:
            if debug:
                logger.info(f"Plate quality check failed: {quality_reason}")
            # Continue anyway but log the issue
        
        # Check if cropped region is valid
        if cropped.size == 0:
            logger.warning("Cropped region is empty")
            return ""
        
        # Save original cropped image for debugging
        if save_debug_images and debug_dir is not None:
            try:
                # Save original color cropped image
                cropped_path = debug_dir / f"plate_{debug_counter:04d}_1_cropped.jpg"
                cv2.imwrite(str(cropped_path), cropped)
                
                # Save grayscale version for comparison
                gray_cropped = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
                gray_path = debug_dir / f"plate_{debug_counter:04d}_2_grayscale.jpg"
                cv2.imwrite(str(gray_path), gray_cropped)
                
                logger.info(f"Saved debug images: plate_{debug_counter:04d}_*.jpg")
            except Exception as e:
                logger.error(f"Failed to save debug image: {e}")
        
        # Apply preprocessing - keep COLOR image for EasyOCR
        preprocessed = preprocess_plate_image(
            cropped,
            enable_upscale=enable_upscale,
            convert_grayscale=False,  # Keep color for PaddleOCR
            enable_sharpen=enable_sharpen,
            enable_blur=enable_blur,
            min_width=150,
            scale_factor=2.5
        )
        
        # Log preprocessed image size for debugging
        if debug:
            logger.info(f"OCR Preprocessed image size: {preprocessed.shape}")
        
        # Save preprocessed image for debugging
        if save_debug_images and debug_dir is not None:
            try:
                preprocessed_path = debug_dir / f"plate_{debug_counter:04d}_3_preprocessed.jpg"
                cv2.imwrite(str(preprocessed_path), preprocessed)
            except Exception as e:
                logger.error(f"Failed to save preprocessed debug image: {e}")
        
        # Get OCR reader and perform recognition
        reader = get_ocr_reader()
        
        # Call EasyOCR with allowlist for license plate characters
        # This restricts OCR to only recognize valid plate characters
        results = reader.readtext(
            preprocessed,
            allowlist=PLATE_WHITELIST_CHARS,
            detail=1,
            paragraph=False
        )
        
        # Debug: Log raw OCR results
        if debug:
            logger.info(f"EasyOCR Raw results: {results}")
        
        # Handle empty results
        if results is None or len(results) == 0:
            if debug:
                logger.info("EasyOCR returned no results")
            return ""
        
        # EasyOCR returns: [(bbox, text, confidence), ...]
        # Where bbox is [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]
        
        # Collect all valid detections with confidence >= min_confidence
        valid_detections = []
        
        # Handle EasyOCR output format
        for detection in results:
            if detection is None or len(detection) < 3:
                continue
            
            bbox, detected_text, confidence = detection
            
            if detected_text is None or not isinstance(detected_text, str):
                continue
            
            # Debug: Log each detected text
            if debug:
                logger.info(f"OCR Detected: '{detected_text}' (conf: {confidence:.2f})")
            
            # Skip if below minimum confidence
            if confidence < min_confidence:
                if debug:
                    logger.info(f"Skipping low confidence: {confidence:.2f} < {min_confidence}")
                continue
            
            # Clean the text: remove extra spaces and convert to uppercase
            cleaned_text = detected_text.strip().upper()
            
            # Remove common OCR noise characters but keep alphanumeric and hyphen
            cleaned_text = re.sub(r'[^A-Z0-9\-]', '', cleaned_text)
            
            # Apply post-processing sanitization to remove noise text
            cleaned_text = sanitize_ocr_output(cleaned_text)
            
            # Apply character mapping for common OCR errors
            cleaned_text = apply_character_mapping(cleaned_text)
            
            # Skip empty results after cleaning
            if not cleaned_text:
                continue
            
            # Get x-position for sorting (leftmost point of bbox)
            # bbox format: [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]
            x_position = bbox[0][0] if bbox and len(bbox) > 0 else 0
            
            # Apply Philippine plate validation if enabled
            if has_ph_plates:
                is_valid, formatted_text = validate_philippine_plate(cleaned_text)
                valid_detections.append({
                    'text': formatted_text if is_valid else cleaned_text,
                    'confidence': confidence,
                    'length': len(cleaned_text),
                    'is_ph_valid': is_valid,
                    'raw_text': detected_text,
                    'x_position': x_position
                })
            else:
                # No Philippine validation - use cleaned result
                valid_detections.append({
                    'text': cleaned_text,
                    'confidence': confidence,
                    'length': len(cleaned_text),
                    'is_ph_valid': False,
                    'raw_text': detected_text,
                    'x_position': x_position
                })
        
        # Return empty string if no detections meet threshold
        if not valid_detections:
            return ""
        
        # For single valid detection, use it directly
        if len(valid_detections) == 1:
            return str(valid_detections[0]['text']).strip()
        
        # For multiple detections: COMBINE all text blocks from left to right
        # This handles cases like "NBC" and "1234" being detected separately
        # Sort by x-position (left to right) to maintain reading order
        valid_detections.sort(key=lambda x: x.get('x_position', 0))
        
        # Combine all detected text blocks
        combined_text = ' '.join(d['text'] for d in valid_detections)
        combined_text = combined_text.replace(' ', '')  # Remove spaces for plate format
        
        # Calculate average confidence
        avg_confidence = sum(d['confidence'] for d in valid_detections) / len(valid_detections)
        
        if debug:
            logger.info(f"Combined {len(valid_detections)} text blocks: '{combined_text}' (avg conf: {avg_confidence:.2f})")
        
        # Apply Philippine plate validation to combined text if enabled
        if has_ph_plates:
            is_valid, formatted_text = validate_philippine_plate(combined_text)
            if is_valid:
                combined_text = formatted_text
        
        # Log combined detection
        logger.debug(
            f"Multiple detections combined: '{combined_text}' "
            f"from {len(valid_detections)} blocks (avg conf: {avg_confidence:.2f})"
        )
        
        return str(combined_text).strip()
    
    except Exception as e:
        logger.error(f"OCR error: {e}")
        return ""


class DuplicateTracker:
    """
    Track recently detected license plates to prevent duplicate logging.
    
    Maintains a time-based cache of detected plates with their timestamps
    and confidence scores. Prevents the same plate from being logged
    multiple times within a configurable cooldown period.
    
    Attributes:
        cooldown_seconds: Time window (seconds) to consider plates as duplicates.
        keep_highest_confidence: If True, updates entry with higher confidence.
        seen_plates: Dict mapping plate_text to (timestamp, confidence, frame_number).
    """
    
    def __init__(self, cooldown_seconds: float = 5.0, keep_highest_confidence: bool = True):
        """
        Initialize the duplicate tracker.
        
        Args:
            cooldown_seconds: Cooldown period in seconds. Default: 5.0
            keep_highest_confidence: Keep highest confidence reading. Default: True
        """
        self.cooldown_seconds = cooldown_seconds
        self.keep_highest_confidence = keep_highest_confidence
        self.seen_plates: Dict[str, Dict[str, Any]] = {}
    
    def is_duplicate(self, plate_text: str, confidence: float, current_time: datetime = None) -> bool:
        """
        Check if a plate detection is a duplicate.
        
        A plate is considered a duplicate if it was seen within the cooldown window.
        If keep_highest_confidence is True and new confidence is higher, it's not
        considered a duplicate (allows updating with better detection).
        
        Args:
            plate_text: The detected plate text.
            confidence: Detection confidence score.
            current_time: Current timestamp. If None, uses datetime.now().
        
        Returns:
            bool: True if this is a duplicate detection that should be skipped.
        """
        if not plate_text:
            return True  # Empty plates are always duplicates
        
        if current_time is None:
            current_time = datetime.now()
        
        # Clean up old entries
        self._cleanup_old_entries(current_time)
        
        # Check if plate was seen recently
        if plate_text in self.seen_plates:
            entry = self.seen_plates[plate_text]
            time_diff = (current_time - entry['timestamp']).total_seconds()
            
            # Within cooldown window
            if time_diff <= self.cooldown_seconds:
                # If new confidence is higher, allow update
                if self.keep_highest_confidence and confidence > entry['confidence']:
                    return False  # Not a duplicate - better detection
                return True  # Duplicate - skip
        
        return False  # New plate or outside cooldown window
    
    def add_detection(
        self,
        plate_text: str,
        confidence: float,
        frame_number: int,
        bbox: List[float] = None,
        current_time: datetime = None
    ) -> None:
        """
        Add or update a plate detection in the tracker.
        
        Args:
            plate_text: The detected plate text.
            confidence: Detection confidence score.
            frame_number: Frame number where plate was detected.
            bbox: Bounding box coordinates [x1, y1, x2, y2].
            current_time: Current timestamp. If None, uses datetime.now().
        """
        if not plate_text:
            return
        
        if current_time is None:
            current_time = datetime.now()
        
        self.seen_plates[plate_text] = {
            'timestamp': current_time,
            'confidence': confidence,
            'frame_number': frame_number,
            'bbox': bbox or []
        }
    
    def _cleanup_old_entries(self, current_time: datetime) -> None:
        """
        Remove entries outside the cooldown window.
        
        Args:
            current_time: Current timestamp for comparison.
        """
        cutoff_time = current_time - timedelta(seconds=self.cooldown_seconds * 2)
        plates_to_remove = [
            plate for plate, entry in self.seen_plates.items()
            if entry['timestamp'] < cutoff_time
        ]
        for plate in plates_to_remove:
            del self.seen_plates[plate]
    
    def reset(self) -> None:
        """Clear all tracked plates."""
        self.seen_plates.clear()


def ocr_worker_thread(ocr_queue: queue.Queue, results_dict: Dict, has_ph_plates: bool):
    """
    Worker thread for processing OCR requests asynchronously.
    
    This runs in a separate thread to prevent OCR from blocking the main detection loop.
    
    Args:
        ocr_queue: Queue containing OCR tasks (detection_id, img, bbox, min_confidence)
        results_dict: Shared dictionary to store OCR results
        has_ph_plates: Whether to apply Philippine plate validation
    """
    logger.info("OCR worker thread started")
    
    while True:
        try:
            # Get task from queue (blocking)
            task = ocr_queue.get(timeout=1.0)
            
            if task is None:  # Poison pill to stop thread
                logger.info("OCR worker thread stopping")
                break
            
            detection_id, img, bbox, min_confidence = task
            
            # Perform OCR
            ocr_text = ocr_image(
                img,
                bbox,
                min_confidence=min_confidence,
                enable_upscale=True,
                enable_sharpen=True,
                has_ph_plates=has_ph_plates,
                debug=False  # Disable debug in worker thread
            )
            
            # Store result
            results_dict[detection_id] = ocr_text
            
            # Mark task as done
            ocr_queue.task_done()
            
        except queue.Empty:
            continue
        except Exception as e:
            logger.error(f"OCR worker error: {e}")
            ocr_queue.task_done()


class DetectionPredictor(BasePredictor):
    """
    Detection predictor class for license plate detection and recognition.
    
    This class extends BasePredictor to provide specialized functionality
    for detecting license plates and performing OCR on detected regions.
    
    Features:
    - License plate detection with YOLOv8
    - OCR with PaddleOCR and preprocessing
    - Philippine plate validation
    - Temporal duplicate prevention
    - JSON export of detections
    
    Attributes:
        Inherits all attributes from BasePredictor.
        duplicate_tracker: Tracks recent detections to prevent duplicates.
        detections_log: List of all detections for JSON export.
        camera_id: Camera identifier for multi-camera setups.
        enable_duplicate_prevention: Enable/disable duplicate filtering.
        save_json: Enable/disable JSON output.
    """
    
    def __init__(self, cfg=None, overrides=None):
        """Initialize the DetectionPredictor with duplicate tracking and JSON export."""
        super().__init__(cfg, overrides)
        
        # Initialize duplicate tracker
        self.duplicate_tracker = DuplicateTracker(
            cooldown_seconds=getattr(cfg, 'duplicate_cooldown', 5.0),
            keep_highest_confidence=True
        )
        
        # Storage for JSON export
        self.detections_log: List[Dict[str, Any]] = []
        
        # Camera identification
        self.camera_id = getattr(cfg, 'camera_id', 'camera_0')
        
        # Feature flags
        self.enable_duplicate_prevention = getattr(cfg, 'enable_duplicate_prevention', True)
        self.save_json = getattr(cfg, 'save_json', True)
        self.has_ph_plates = getattr(cfg, 'has_ph_plates', True)
        self.flip_webcam = getattr(cfg, 'flip_webcam', True)  # Flip webcam horizontally
        
        # Frame skipping for performance optimization
        self.frame_skip = max(1, getattr(cfg, 'frame_skip', 1))  # Process every Nth frame (min: 1)
        self.frame_counter = 0  # Track current frame number
        
        # Threading for async OCR processing
        self.ocr_queue = queue.Queue(maxsize=2)  # Limit queue size to prevent memory issues
        self.ocr_results = {}  # Cache OCR results by detection ID
        self.ocr_thread = None
        self.ocr_thread_running = False
        
        # OCR text logging to file
        self.save_ocr_log = getattr(cfg, 'save_ocr_log', True)  # Enable OCR logging to txt
        self.ocr_log_path = None  # Will be set when save_dir is available
        
        # Debug: Save OCR input images for troubleshooting
        self.save_ocr_debug_images = getattr(cfg, 'save_ocr_debug_images', True)
        self.ocr_debug_counter = 0  # Counter for unique filenames
        self.ocr_debug_dir = None  # Will be set when save_dir is available
        
        # ====== ALPR Stabilization Pipeline ======
        self.alpr_enabled = getattr(cfg, 'alpr_pipeline_enabled', ALPR_PIPELINE_ENABLED)
        if self.alpr_enabled:
            # Create pipeline configuration
            pipeline_config = PipelineConfig(
                region=getattr(cfg, 'alpr_region', ALPR_REGION),
                voting_window=getattr(cfg, 'alpr_voting_window', ALPR_VOTING_WINDOW),
                min_votes=getattr(cfg, 'alpr_min_votes', ALPR_MIN_VOTES),
                consensus_threshold=getattr(cfg, 'alpr_consensus_threshold', ALPR_CONSENSUS_THRESHOLD),
                smoothing_alpha=getattr(cfg, 'alpr_smoothing_alpha', ALPR_SMOOTHING_ALPHA),
                bbox_padding=getattr(cfg, 'alpr_bbox_padding', ALPR_BBOX_PADDING),
                min_ocr_confidence=0.3,
                use_edit_distance=True,
                use_adaptive_smoothing=True,
                enable_correction=True,
                strict_validation=False
            )
            
            # Initialize ALPR pipeline (OCR function will be set later)
            self.alpr_pipeline = ALPRPipeline(pipeline_config, ocr_func=None)
            logger.info(f"ALPR stabilization pipeline enabled (region={pipeline_config.region})")
        else:
            self.alpr_pipeline = None
            logger.info("ALPR pipeline disabled - using legacy OCR processing")

    def get_annotator(self, img) -> Annotator:
        """
        Create an annotator instance for drawing on the image.
        
        Args:
            img: Input image to annotate.
        
        Returns:
            Annotator: Configured annotator instance.
        """
        return Annotator(
            img, 
            line_width=self.args.line_thickness, 
            example=str(self.model.names)
        )
    
    def export_detections_json(self) -> Optional[Path]:
        """
        Export all detections to JSON file.
        
        JSON format:
        {
            "timestamp": "ISO 8601 format",
            "camera_id": "camera identifier",
            "detections": [
                {
                    "plate_text": "ABC-1234",
                    "confidence": 0.85,
                    "bbox": [x1, y1, x2, y2],
                    "frame_number": 123,
                    "is_valid_format": true,
                    "raw_ocr_text": "ABC 1234"
                }
            ]
        }
        
        Returns:
            Optional[Path]: Path to saved JSON file, or None if save failed.
        """
        if not self.save_json or not self.detections_log:
            return None
        
        try:
            # Create output directory if it doesn't exist
            json_dir = self.save_dir / 'json'
            json_dir.mkdir(parents=True, exist_ok=True)
            
            # Generate filename with timestamp
            timestamp = datetime.now()
            filename = f"detections_{timestamp.strftime('%Y%m%d_%H%M%S')}.json"
            json_path = json_dir / filename
            
            # Prepare JSON data
            json_data = {
                "timestamp": timestamp.isoformat(),
                "camera_id": self.camera_id,
                "total_detections": len(self.detections_log),
                "detections": self.detections_log
            }
            
            # Write JSON file
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Detections exported to: {json_path}")
            return json_path
        
        except Exception as e:
            logger.error(f"Failed to export JSON: {e}")
            return None

    def _create_ocr_wrapper(self):
        """
        Create an OCR function wrapper for the ALPR pipeline.
        
        Returns:
            Callable: OCR function compatible with ALPR pipeline
        """
        def ocr_wrapper(img, bbox, min_confidence):
            """OCR wrapper for ALPR pipeline."""
            self.ocr_debug_counter += 1
            
            result = ocr_image(
                img,
                bbox,
                min_confidence=min_confidence,
                enable_upscale=True,
                enable_sharpen=True,
                has_ph_plates=False,
                debug=False,  # Reduce noise in logs
                save_debug_images=self.save_ocr_debug_images,
                debug_dir=self.ocr_debug_dir,
                debug_counter=self.ocr_debug_counter
            )
            
            return result
        
        return ocr_wrapper
    
    def _process_with_alpr_pipeline(
        self,
        im0: np.ndarray,
        det: torch.Tensor,
        frame: int,
        current_time: datetime,
        gn: torch.Tensor
    ) -> List[PlateResult]:
        """
        Process detections through the ALPR stabilization pipeline.
        
        This method:
        1. Converts detections to pipeline format
        2. Updates the tracker
        3. Performs smoothed OCR
        4. Applies temporal voting
        5. Post-processes results
        
        Args:
            im0: Original image (BGR)
            det: Detection tensor from YOLO
            frame: Current frame number
            current_time: Current timestamp
            gn: Normalization gain tensor
        
        Returns:
            List[PlateResult]: Stabilized plate results
        """
        # Set OCR function if not already set
        if self.alpr_pipeline.ocr_func is None:
            self.alpr_pipeline.set_ocr_function(self._create_ocr_wrapper())
        
        # Convert detections to pipeline format
        detections = []
        for *xyxy, conf, cls in det:
            bbox = [float(x) for x in xyxy]
            detections.append({
                'bbox': bbox,
                'confidence': float(conf),
                'class': int(cls)
            })
        
        # Only process OCR on skip interval frames
        should_process_ocr = (self.frame_counter % self.frame_skip == 0)
        
        # Process through ALPR pipeline
        results = self.alpr_pipeline.process_frame(
            im0,
            detections,
            frame,
            perform_ocr=should_process_ocr
        )
        
        # Log and save results
        for result in results:
            if result.plate_text and result.is_finalized:
                # Log finalized plates to JSON
                if self.save_json:
                    detection_entry = {
                        "plate_text": result.plate_text,
                        "confidence": result.confidence,
                        "bbox": [float(x) for x in result.bbox],
                        "frame_number": frame,
                        "is_valid_format": result.format_name is not None,
                        "format_name": result.format_name,
                        "track_id": result.track_id,
                        "raw_ocr_text": result.ocr_raw,
                        "timestamp": current_time.isoformat(),
                        "is_finalized": result.is_finalized
                    }
                    
                    # Only add if not already logged (check by track_id)
                    if not any(d.get('track_id') == result.track_id and d.get('is_finalized')
                              for d in self.detections_log):
                        self.detections_log.append(detection_entry)
                        logger.info(
                            f"[ALPR] Finalized plate: Track {result.track_id} = "
                            f"'{result.plate_text}' (conf={result.confidence:.2f})"
                        )
                
                # Log to OCR text file
                if self.save_ocr_log and self.ocr_log_path:
                    log_ocr_result(
                        log_file_path=self.ocr_log_path,
                        bbox=[float(x) for x in result.bbox],
                        raw_ocr=result.ocr_raw,
                        clean_ocr=result.plate_text,
                        confidence=result.confidence,
                        frame_index=frame,
                        timestamp=current_time
                    )
        
        return results
    
    def _draw_alpr_result(self, result: PlateResult, im0: np.ndarray):
        """
        Draw ALPR pipeline result on image.
        
        Args:
            result: PlateResult from ALPR pipeline
            im0: Image to draw on
        """
        if not (self.args.save or self.args.save_crop or self.args.show):
            return
        
        # Get bounding box (use smoothed bbox)
        xyxy = result.bbox
        
        # Format display label
        if result.plate_text:
            if result.is_finalized:
                # Finalized - show with checkmark
                display_label = f"[OK] PLATE: {result.plate_text} ({result.confidence:.2f})"
            else:
                # Not finalized - show current best guess
                display_label = f"PLATE: {result.plate_text} ({result.confidence:.2f})"
        else:
            # No OCR result yet
            display_label = f"PLATE: ... ({result.confidence:.2f})"
        
        # Add track ID to label for debugging
        display_label = f"T{result.track_id}: {display_label}"
        
        # Limit label length
        max_label_length = 50
        if len(display_label) > max_label_length:
            display_label = display_label[:max_label_length-3] + "..."
        
        # Choose color based on finalization status
        if result.is_finalized:
            color = (0, 255, 0)  # Green for finalized
        elif result.plate_text:
            color = (0, 255, 255)  # Yellow for in-progress
        else:
            color = (255, 0, 0)  # Blue for no OCR yet
        
        # Draw bounding box and label
        self.annotator.box_label(xyxy, display_label, color=color)

    def preprocess(self, img):
        """
        Preprocess the input image for model inference.
        
        Converts the image to a tensor, moves it to the appropriate device,
        and normalizes pixel values from [0, 255] to [0.0, 1.0].
        
        Args:
            img: Input image as numpy array (H, W, C).
        
        Returns:
            torch.Tensor: Preprocessed image tensor.
        """
        # Convert numpy array to tensor and move to device
        img = torch.from_numpy(img).to(self.model.device)
        
        # Convert to appropriate precision (FP16 or FP32)
        img = img.half() if self.model.fp16 else img.float()
        
        # Normalize from [0, 255] to [0.0, 1.0]
        img /= 255.0
        
        return img

    def postprocess(self, preds, img, orig_img):
        """
        Apply post-processing to model predictions.
        
        Performs Non-Maximum Suppression (NMS) to filter overlapping detections
        and scales bounding boxes back to original image dimensions.
        
        Args:
            preds: Raw model predictions.
            img: Preprocessed input image tensor.
            orig_img: Original input image(s).
        
        Returns:
            list: Filtered and scaled predictions.
        """
        # Apply Non-Maximum Suppression
        preds = ops.non_max_suppression(
            preds,
            self.args.conf,
            self.args.iou,
            agnostic=self.args.agnostic_nms,
            max_det=self.args.max_det
        )

        # Scale boxes to original image dimensions
        for i, pred in enumerate(preds):
            if len(pred) > 0:
                # Determine original image shape
                shape = orig_img[i].shape if self.webcam else orig_img.shape
                # Scale coordinates
                pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], shape).round()

        return preds

    def write_results(self, idx: int, preds, batch) -> str:
        """
        Process detections and write results to output.
        
        This method handles:
        - Frame skipping for performance optimization
        - Annotating detected license plates on the image
        - Performing OCR on detected regions
        - Duplicate detection prevention
        - JSON logging for export
        - Saving results to files if configured
        
        Args:
            idx: Index of current prediction in batch.
            preds: Model predictions for current batch.
            batch: Tuple containing (path, processed_image, original_image).
        
        Returns:
            str: Log string describing detections.
        """
        p, im, im0 = batch
        log_string = ""
        
        # Expand dimensions if needed for batch processing
        if len(im.shape) == 3:
            im = im[None]
        
        self.seen += 1
        
        # Frame skipping logic - skip processing if not on interval
        # Always draw on frame, but skip expensive OCR processing
        self.frame_counter += 1
        should_process_ocr = (self.frame_counter % self.frame_skip == 0)
        
        # Make a copy of original image for annotation
        im0 = im0.copy()
        
        # Flip webcam feed horizontally if enabled (mirror mode)
        if self.webcam and self.flip_webcam:
            im0 = cv2.flip(im0, 1)
        
        # Handle webcam batch mode
        if self.webcam:
            log_string += f'{idx}: '
            frame = self.dataset.count
        else:
            frame = getattr(self.dataset, 'frame', 0)

        # Store data path and setup output path
        self.data_path = p
        self.txt_path = str(self.save_dir / 'labels' / p.stem) + (
            '' if self.dataset.mode == 'image' else f'_{frame}'
        )
        
        # Add image dimensions to log
        log_string += '%gx%g ' % im.shape[2:]
        
        # Create annotator for drawing
        self.annotator = self.get_annotator(im0)

        # Get predictions for current index
        det = preds[idx]
        
        # Mirror bounding box x-coordinates if webcam is flipped
        # This ensures the bounding boxes align with the flipped image
        if self.webcam and self.flip_webcam and len(det) > 0:
            img_width = im0.shape[1]
            det_flipped = det.clone()
            # Swap x1 and x2, and mirror them
            det_flipped[:, 0] = img_width - det[:, 2]  # new x1 = width - old x2
            det_flipped[:, 2] = img_width - det[:, 0]  # new x2 = width - old x1
            det = det_flipped
        
        self.all_outputs.append(det)
        
        # Return early if no detections
        if len(det) == 0:
            return log_string
        
        # Count detections per class
        for c in det[:, 5].unique():
            n = (det[:, 5] == c).sum()
            log_string += f"{n} {self.model.names[int(c)]}{'s' * (n > 1)}, "
        
        # Process each detection
        gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain (w, h, w, h)
        current_time = datetime.now()
        
        # Initialize OCR log file path if not set
        if self.ocr_log_path is None and self.save_ocr_log:
            self.ocr_log_path = self.save_dir / OCR_LOG_FILENAME
        
        # Initialize OCR debug image directory
        if self.ocr_debug_dir is None and self.save_ocr_debug_images:
            self.ocr_debug_dir = self.save_dir / 'ocr_debug'
            self.ocr_debug_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"OCR debug images will be saved to: {self.ocr_debug_dir}")
        
        # ====== ALPR Pipeline Processing ======
        if self.alpr_enabled and self.alpr_pipeline is not None:
            # Process detections through the stabilization pipeline
            plate_results = self._process_with_alpr_pipeline(
                im0, det, frame, current_time, gn
            )
            
            # Draw results from ALPR pipeline
            for result in plate_results:
                self._draw_alpr_result(result, im0)
            
            return log_string
        
        # ====== Legacy Processing (when ALPR pipeline is disabled) ======
        for *xyxy, conf, cls in reversed(det):
            # Convert bbox to list for JSON
            bbox_coords = [float(x) for x in xyxy]
            
            # Initialize OCR variables
            ocr_text = ""
            raw_ocr_text = ""
            ocr_confidence = 0.0  # OCR-specific confidence
            is_valid_format = False
            is_duplicate = False
            
            # Only perform OCR on frames that match skip interval
            if should_process_ocr:
                # Increment debug counter for unique filenames
                self.ocr_debug_counter += 1
                
                # Perform OCR on detected license plate
                # Using lower confidence threshold (0.3) and color image processing
                # Debug mode enabled to see raw OCR output
                ocr_result = ocr_image(
                    im0,
                    tuple(xyxy),
                    min_confidence=0.3,  # Lower threshold to see more results
                    enable_upscale=True,
                    enable_sharpen=True,
                    has_ph_plates=False,  # Disable strict PH validation for now
                    debug=True,  # Enable debug logging
                    save_debug_images=self.save_ocr_debug_images,
                    debug_dir=self.ocr_debug_dir,
                    debug_counter=self.ocr_debug_counter
                )
                
                # ocr_image returns cleaned text
                ocr_text = ocr_result
                raw_ocr_text = ocr_result
                ocr_confidence = float(conf)
                
                # Log OCR result
                if ocr_text:
                    logger.info(f"OCR Result: '{ocr_text}' (det conf: {conf:.2f})")
                    is_valid_format = True  # Consider any result as valid for now
                else:
                    logger.info("OCR returned empty result")
                
                # Log OCR result to terminal and text file
                if self.save_ocr_log and ocr_text:
                    log_ocr_result(
                        log_file_path=self.ocr_log_path,
                        bbox=bbox_coords,
                        raw_ocr=raw_ocr_text,
                        clean_ocr=ocr_text,
                        confidence=ocr_confidence,
                        frame_index=frame,
                        timestamp=current_time
                    )
                
                # Check for duplicates
                if self.enable_duplicate_prevention and ocr_text:
                    is_duplicate = self.duplicate_tracker.is_duplicate(
                        ocr_text,
                        float(conf),
                        current_time
                    )
                    
                    if not is_duplicate:
                        # Add to tracker
                        self.duplicate_tracker.add_detection(
                            ocr_text,
                            float(conf),
                            frame,
                            bbox_coords,
                            current_time
                        )
                        
                        # Log to JSON export list
                        if self.save_json and ocr_text:
                            detection_entry = {
                                "plate_text": ocr_text,
                                "confidence": float(conf),
                                "bbox": bbox_coords,
                                "frame_number": int(frame),
                                "is_valid_format": is_valid_format,
                                "raw_ocr_text": raw_ocr_text,
                                "timestamp": current_time.isoformat(),
                                "class": self.model.names[int(cls)]
                            }
                            self.detections_log.append(detection_entry)
                            logger.info(f"New detection: {ocr_text} (conf: {conf:.2f})")
                    else:
                        logger.debug(f"Duplicate detection skipped: {ocr_text}")
            
            # Save to text file if configured
            if self.args.save_txt:
                # Convert to normalized xywh format
                xywh = (ops.xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()
                line = (cls, *xywh, conf) if self.args.save_conf else (cls, *xywh)
                with open(f'{self.txt_path}.txt', 'a') as f:
                    f.write(('%g ' * len(line)).rstrip() % line + '\n')

            # Add annotation to image
            if self.args.save or self.args.save_crop or self.args.show:
                c = int(cls)
                
                # Get class label with confidence
                class_label = None if self.args.hide_labels else (
                    self.model.names[c] if self.args.hide_conf 
                    else f'{self.model.names[c]} {conf:.2f}'
                )
                
                # Format display label: "PLATE: ABC1234 (0.92)" with OCR confidence
                # If OCR text is available, show formatted plate text
                # Otherwise fall back to class label with detection confidence
                if ocr_text and ocr_text != "UNREADABLE":
                    # Format: PLATE: ABC1234 (0.92)
                    display_label = f"PLATE: {ocr_text} ({conf:.2f})"
                elif ocr_text == "UNREADABLE":
                    # Show unreadable status with confidence
                    display_label = f"PLATE: UNREADABLE ({conf:.2f})"
                else:
                    # No OCR result - show class and confidence
                    display_label = class_label or f"{conf:.2f}"
                
                # Debug: Log OCR status for troubleshooting
                logger.info(f"OCR Debug - Text: '{ocr_text}', Processed: {should_process_ocr}, Frame: {self.frame_counter}/{self.frame_skip}")
                # Add status indicators for duplicates
                if is_duplicate:
                    display_label = f"[DUP] {display_label}"
                
                # Ensure text rendering does not exceed image bounds
                # The Annotator handles this internally, but we limit label length
                max_label_length = 50
                if len(display_label) > max_label_length:
                    display_label = display_label[:max_label_length-3] + "..."
                
                # Draw bounding box and label
                self.annotator.box_label(xyxy, display_label, color=colors(c, True))
            
            # Save cropped detection if configured (skip duplicates)
            if self.args.save_crop and not is_duplicate:
                c = int(cls)  # ensure c is defined for crop saving
                imc = im0.copy()
                save_one_box(
                    xyxy,
                    imc,
                    file=self.save_dir / 'crops' / self.model.names[c] / f'{self.data_path.stem}.jpg',
                    BGR=True
                )

        return log_string


@hydra.main(version_base=None, config_path=str(DEFAULT_CONFIG.parent), config_name=DEFAULT_CONFIG.name)
def predict(cfg):
    """
    Main prediction function entry point.
    
    Initializes the predictor with configuration and runs inference
    on the specified source. Exports detections to JSON at completion.
    
    Args:
        cfg: Hydra configuration object containing model, source, and other settings.
    """
    # Set default model if not specified
    cfg.model = cfg.model or "yolov8n.pt"
    
    # Validate and set image size
    cfg.imgsz = check_imgsz(cfg.imgsz, min_dim=2)
    
    # Set default source if not specified
    cfg.source = cfg.source if cfg.source is not None else ROOT / "assets"
    
    # Force CPU device if CUDA is not available
    if not torch.cuda.is_available():
        logger.info("CUDA not available, forcing CPU device")
        cfg.device = 'cpu'
    
    # Log frame skip configuration
    frame_skip = getattr(cfg, 'frame_skip', 1)
    if frame_skip > 1:
        logger.info(f"Frame skipping enabled: Processing every {frame_skip} frame(s)")
        logger.info(f"Expected performance boost: ~{((frame_skip-1)/frame_skip)*100:.0f}% reduction in OCR calls")
    
    # Log ALPR pipeline configuration
    alpr_enabled = getattr(cfg, 'alpr_pipeline_enabled', ALPR_PIPELINE_ENABLED)
    if alpr_enabled:
        logger.info("=" * 60)
        logger.info("ALPR Stabilization Pipeline ENABLED")
        logger.info("Features: Tracking + BBox Smoothing + Temporal Voting + Post-Processing")
        logger.info("=" * 60)
    
    # Create and run predictor
    predictor = DetectionPredictor(cfg)
    
    # Start OCR worker thread for async processing
    if predictor.frame_skip > 1:
        predictor.ocr_thread_running = True
        predictor.ocr_thread = threading.Thread(
            target=ocr_worker_thread,
            args=(predictor.ocr_queue, predictor.ocr_results, predictor.has_ph_plates),
            daemon=True
        )
        predictor.ocr_thread.start()
        logger.info("OCR async processing enabled")
    
    try:
        predictor()
    finally:
        # Stop OCR worker thread
        if predictor.ocr_thread and predictor.ocr_thread_running:
            predictor.ocr_queue.put(None)  # Poison pill
            predictor.ocr_thread.join(timeout=2.0)
    
    # Export detections to JSON
    if predictor.save_json:
        json_path = predictor.export_detections_json()
        if json_path:
            logger.info(f"Detection summary: {len(predictor.detections_log)} unique plates")
    
    # Log ALPR pipeline statistics if enabled
    if predictor.alpr_enabled and predictor.alpr_pipeline is not None:
        stats = predictor.alpr_pipeline.get_statistics()
        logger.info("=" * 60)
        logger.info("ALPR Pipeline Statistics:")
        logger.info(f"  Total frames processed: {stats['frame_count']}")
        logger.info(f"  Total detections: {stats['total_detections']}")
        logger.info(f"  Total tracks created: {stats['total_tracks_created']}")
        logger.info(f"  Finalized plates: {stats['finalized_plates']}")
        logger.info("=" * 60)


if __name__ == "__main__":
    predict()