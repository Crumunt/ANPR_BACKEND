"""
Pytest Configuration and Shared Fixtures

Provides common fixtures used across all test modules.

Author: GitHub Copilot
License: GPL-3.0
"""

import os
import sys
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from unittest.mock import Mock, MagicMock

import pytest
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Set testing environment
os.environ['FLASK_ENV'] = 'testing'


# ============================================
# Common Fixtures
# ============================================

@pytest.fixture(scope='session')
def project_root_path():
    """Get project root directory."""
    return project_root


@pytest.fixture
def temp_directory():
    """Create and cleanup temporary directory."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def sample_image_array():
    """Create sample image as numpy array."""
    # Create 100x200 BGR image
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    # Add white rectangle (simulating plate region)
    img[30:70, 20:180] = 255
    return img


@pytest.fixture
def sample_image_path(temp_directory, sample_image_array):
    """Create sample image file and return path."""
    import cv2
    img_path = temp_directory / 'test_image.jpg'
    cv2.imwrite(str(img_path), sample_image_array)
    return img_path


@pytest.fixture
def sample_video_path(temp_directory):
    """Create sample video file and return path."""
    import cv2
    video_path = temp_directory / 'test_video.mp4'
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(video_path), fourcc, 10.0, (200, 100))
    
    for _ in range(10):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        frame[30:70, 20:180] = 255
        out.write(frame)
    
    out.release()
    return video_path


@pytest.fixture
def mock_bounding_box():
    """Create mock BoundingBox."""
    from models import BoundingBox
    return BoundingBox(x1=100.0, y1=200.0, x2=300.0, y2=250.0)


@pytest.fixture
def mock_plate_detection(mock_bounding_box):
    """Create mock PlateDetection."""
    from models import PlateDetection
    return PlateDetection(
        plate_text='ABC1234',
        confidence=0.95,
        bbox=mock_bounding_box,
        raw_text='A8C-1234',
        timestamp=datetime.now(),
        source_path='/test/image.jpg',
        frame_number=None,
        track_id=1,
        is_finalized=True,
        format_name='PH_ABC-1234'
    )


@pytest.fixture
def mock_detection_response(mock_plate_detection):
    """Create mock DetectionResponse."""
    from models import DetectionResponse
    return DetectionResponse(
        request_id='test-request-id',
        timestamp=datetime.now(),
        source_type='image',
        total_detections=1,
        unique_plates=1,
        detections=[mock_plate_detection],
        processing_time_ms=150.5
    )


@pytest.fixture
def mock_alpr_service():
    """Create mock ALPR service."""
    service = MagicMock()
    service.is_ready.return_value = True
    return service


# ============================================
# Flask App Fixtures
# ============================================

@pytest.fixture
def app_context():
    """Create Flask application context."""
    from app import app
    app.config['TESTING'] = True
    with app.app_context():
        yield app


@pytest.fixture
def test_client(app_context):
    """Create Flask test client."""
    return app_context.test_client()


# ============================================
# Environment Fixtures
# ============================================

@pytest.fixture
def env_production(monkeypatch):
    """Set production environment."""
    monkeypatch.setenv('FLASK_ENV', 'production')
    monkeypatch.setenv('SECRET_KEY', 'test-secret-key-for-testing-only')


@pytest.fixture
def env_development(monkeypatch):
    """Set development environment."""
    monkeypatch.setenv('FLASK_ENV', 'development')


@pytest.fixture
def env_testing(monkeypatch):
    """Set testing environment."""
    monkeypatch.setenv('FLASK_ENV', 'testing')


# ============================================
# Cleanup Fixtures
# ============================================

@pytest.fixture(autouse=True)
def cleanup_uploads(request, temp_directory):
    """Automatically cleanup uploaded files after tests."""
    yield
    # Cleanup is handled by temp_directory fixture


# ============================================
# Skip Markers
# ============================================

def pytest_configure(config):
    """Configure custom markers."""
    config.addinivalue_line(
        "markers", "integration: mark test as integration test"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )
    config.addinivalue_line(
        "markers", "requires_gpu: mark test as requiring GPU"
    )
    config.addinivalue_line(
        "markers", "requires_model: mark test as requiring model file"
    )


def pytest_collection_modifyitems(config, items):
    """Modify test collection based on environment."""
    import torch
    
    # Skip GPU tests if CUDA not available
    skip_gpu = pytest.mark.skip(reason="CUDA not available")
    for item in items:
        if "requires_gpu" in item.keywords:
            if not torch.cuda.is_available():
                item.add_marker(skip_gpu)
    
    # Skip model tests if model file not present
    skip_model = pytest.mark.skip(reason="Model file not found")
    model_path = project_root / 'best.pt'
    for item in items:
        if "requires_model" in item.keywords:
            if not model_path.exists():
                item.add_marker(skip_model)
