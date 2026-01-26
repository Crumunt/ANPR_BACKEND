#!/usr/bin/env python3
"""
API Integration Tests for ALPR Flask API

Comprehensive tests for all API endpoints including:
- Health check
- Single image detection
- Batch image detection
- Video detection
- Results retrieval
- Error handling
- Input validation

Run with: pytest tests/test_api_integration.py -v

Author: GitHub Copilot
License: GPL-3.0
"""

import io
import os
import json
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from unittest.mock import Mock, patch, MagicMock

import pytest
import numpy as np
import cv2

# Set testing environment before importing app
os.environ['FLASK_ENV'] = 'testing'

# Import app after setting environment
from app import app, alpr_service
from models import PlateDetection, BoundingBox, DetectionResponse


# ============================================
# Test Fixtures
# ============================================

@pytest.fixture
def client():
    """Create test client."""
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    
    with app.test_client() as client:
        yield client


@pytest.fixture
def temp_upload_dir():
    """Create temporary upload directory."""
    temp_dir = tempfile.mkdtemp()
    original_upload = app.config.get('UPLOAD_FOLDER')
    app.config['UPLOAD_FOLDER'] = temp_dir
    
    yield temp_dir
    
    # Cleanup
    app.config['UPLOAD_FOLDER'] = original_upload
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def temp_results_dir():
    """Create temporary results directory."""
    temp_dir = tempfile.mkdtemp()
    original_results = app.config.get('RESULTS_FOLDER')
    app.config['RESULTS_FOLDER'] = temp_dir
    
    yield temp_dir
    
    # Cleanup
    app.config['RESULTS_FOLDER'] = original_results
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def sample_image():
    """Create a sample test image."""
    # Create a simple test image (100x200 BGR)
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    # Add some text-like pattern
    cv2.rectangle(img, (20, 30), (180, 70), (255, 255, 255), -1)
    
    # Encode as JPEG
    _, buffer = cv2.imencode('.jpg', img)
    return io.BytesIO(buffer.tobytes())


@pytest.fixture
def sample_video():
    """Create a sample test video."""
    temp_dir = tempfile.mkdtemp()
    video_path = os.path.join(temp_dir, 'test.mp4')
    
    # Create a simple test video (10 frames)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_path, fourcc, 10.0, (200, 100))
    
    for i in range(10):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        cv2.rectangle(frame, (20, 30), (180, 70), (255, 255, 255), -1)
        out.write(frame)
    
    out.release()
    
    with open(video_path, 'rb') as f:
        video_data = f.read()
    
    shutil.rmtree(temp_dir, ignore_errors=True)
    return io.BytesIO(video_data)


@pytest.fixture
def mock_detection_response():
    """Create mock detection response."""
    bbox = BoundingBox(x1=100.0, y1=200.0, x2=300.0, y2=250.0)
    detection = PlateDetection(
        plate_text='ABC1234',
        confidence=0.95,
        bbox=bbox,
        raw_text='A8C-1234',
        timestamp=datetime.now(),
        source_path='/test/image.jpg',
        frame_number=None,
        track_id=1,
        is_finalized=True,
        format_name='PH_ABC-1234'
    )
    
    return DetectionResponse(
        request_id='test-request-id',
        timestamp=datetime.now(),
        source_type='image',
        total_detections=1,
        unique_plates=1,
        detections=[detection],
        processing_time_ms=150.5
    )


# ============================================
# Health Check Tests
# ============================================

class TestHealthCheck:
    """Test health check endpoint."""
    
    def test_health_check_success(self, client):
        """Test health check returns healthy status."""
        with patch.object(alpr_service, 'is_ready', return_value=True):
            response = client.get('/health')
            assert response.status_code == 200
            
            data = json.loads(response.data)
            assert data['status'] == 'healthy'
            assert data['service'] == 'ALPR API'
            assert data['version'] == '2.0.0'
            assert 'timestamp' in data
            assert data['model_loaded'] is True
    
    def test_health_check_degraded(self, client):
        """Test health check returns degraded when service not ready."""
        with patch.object(alpr_service, 'is_ready', return_value=False):
            response = client.get('/health')
            assert response.status_code == 503
            
            data = json.loads(response.data)
            assert data['status'] == 'degraded'
            assert data['model_loaded'] is False
    
    def test_health_check_includes_config_info(self, client):
        """Test health check includes configuration info."""
        with patch.object(alpr_service, 'is_ready', return_value=True):
            response = client.get('/health')
            data = json.loads(response.data)
            
            assert 'pipeline_enabled' in data
            assert 'rate_limiting' in data
            assert 'device' in data


# ============================================
# Single Image Detection Tests
# ============================================

class TestSingleImageDetection:
    """Test single image detection endpoint."""
    
    def test_detect_no_file(self, client):
        """Test detection fails when no file provided."""
        response = client.post('/api/v1/detect')
        assert response.status_code == 400
        
        data = json.loads(response.data)
        assert data['error'] == 'No file provided'
    
    def test_detect_empty_filename(self, client, sample_image):
        """Test detection fails with empty filename."""
        response = client.post('/api/v1/detect', data={
            'file': (sample_image, '')
        })
        assert response.status_code == 400
        
        data = json.loads(response.data)
        assert data['error'] == 'No file selected'
    
    def test_detect_invalid_file_type(self, client):
        """Test detection fails with invalid file type."""
        response = client.post('/api/v1/detect', data={
            'file': (io.BytesIO(b'test content'), 'test.txt')
        })
        assert response.status_code == 400
        
        data = json.loads(response.data)
        assert data['error'] == 'Invalid file type'
        assert 'allowed_types' in data
    
    def test_detect_invalid_format_param(self, client, sample_image):
        """Test detection fails with invalid format parameter."""
        with patch.object(alpr_service, 'is_ready', return_value=True):
            response = client.post('/api/v1/detect', data={
                'file': (sample_image, 'test.jpg'),
                'format': 'xml'
            })
            assert response.status_code == 400
            
            data = json.loads(response.data)
            assert 'Invalid format' in data['error']
    
    def test_detect_service_unavailable(self, client, sample_image):
        """Test detection returns 503 when service unavailable."""
        with patch.object(alpr_service, 'is_ready', return_value=False):
            response = client.post('/api/v1/detect', data={
                'file': (sample_image, 'test.jpg')
            })
            assert response.status_code == 503
            
            data = json.loads(response.data)
            assert 'not available' in data['error']
    
    def test_detect_json_response(self, client, sample_image, mock_detection_response, 
                                   temp_upload_dir, temp_results_dir):
        """Test detection returns valid JSON response."""
        with patch.object(alpr_service, 'is_ready', return_value=True):
            with patch.object(alpr_service, 'detect_image', return_value=mock_detection_response):
                response = client.post('/api/v1/detect', data={
                    'file': (sample_image, 'test.jpg'),
                    'format': 'json',
                    'save_local': 'true'
                })
                
                assert response.status_code == 200
                assert response.content_type == 'application/json'
                
                data = json.loads(response.data)
                assert 'result_id' in data
                assert 'timestamp' in data
                assert 'source_image' in data
                assert data['total_detections'] == 1
                assert data['unique_plates'] == 1
                assert 'processing_time_ms' in data
                assert len(data['detections']) == 1
                assert data['detections'][0]['plate_text'] == 'ABC1234'
    
    def test_detect_csv_response(self, client, sample_image, mock_detection_response,
                                  temp_upload_dir):
        """Test detection returns valid CSV response."""
        with patch.object(alpr_service, 'is_ready', return_value=True):
            with patch.object(alpr_service, 'detect_image', return_value=mock_detection_response):
                response = client.post('/api/v1/detect', data={
                    'file': (sample_image, 'test.jpg'),
                    'format': 'csv',
                    'save_local': 'false'
                })
                
                assert response.status_code == 200
                assert response.content_type == 'text/csv'
                
                # Check CSV content
                csv_content = response.data.decode('utf-8')
                assert 'result_id' in csv_content
                assert 'plate_text' in csv_content
                assert 'ABC1234' in csv_content
    
    def test_detect_saves_locally(self, client, sample_image, mock_detection_response,
                                   temp_upload_dir, temp_results_dir):
        """Test detection saves results locally when requested."""
        with patch.object(alpr_service, 'is_ready', return_value=True):
            with patch.object(alpr_service, 'detect_image', return_value=mock_detection_response):
                response = client.post('/api/v1/detect', data={
                    'file': (sample_image, 'test.jpg'),
                    'save_local': 'true'
                })
                
                assert response.status_code == 200
                
                data = json.loads(response.data)
                assert data['saved_locally'] is True
                assert data['local_file'] is not None
                
                # Verify file exists
                assert os.path.exists(data['local_file'])
    
    def test_detect_does_not_save_locally(self, client, sample_image, mock_detection_response,
                                           temp_upload_dir):
        """Test detection doesn't save locally when not requested."""
        with patch.object(alpr_service, 'is_ready', return_value=True):
            with patch.object(alpr_service, 'detect_image', return_value=mock_detection_response):
                response = client.post('/api/v1/detect', data={
                    'file': (sample_image, 'test.jpg'),
                    'save_local': 'false'
                })
                
                assert response.status_code == 200
                
                data = json.loads(response.data)
                assert data['saved_locally'] is False
                assert data['local_file'] is None


# ============================================
# Batch Image Detection Tests
# ============================================

class TestBatchImageDetection:
    """Test batch image detection endpoint."""
    
    def test_batch_no_files(self, client):
        """Test batch detection fails when no files provided."""
        response = client.post('/api/v1/detect/batch')
        assert response.status_code == 400
        
        data = json.loads(response.data)
        assert data['error'] == 'No files provided'
    
    def test_batch_empty_files(self, client):
        """Test batch detection fails with empty file list."""
        response = client.post('/api/v1/detect/batch', data={
            'files[]': []
        })
        assert response.status_code == 400
    
    def test_batch_service_unavailable(self, client, sample_image):
        """Test batch detection returns 503 when service unavailable."""
        with patch.object(alpr_service, 'is_ready', return_value=False):
            response = client.post('/api/v1/detect/batch', data={
                'files[]': [(sample_image, 'test.jpg')]
            })
            assert response.status_code == 503
    
    def test_batch_multiple_images(self, client, mock_detection_response, temp_upload_dir):
        """Test batch detection with multiple images."""
        # Create multiple sample images
        images = []
        for i in range(3):
            img = np.zeros((100, 200, 3), dtype=np.uint8)
            _, buffer = cv2.imencode('.jpg', img)
            images.append((io.BytesIO(buffer.tobytes()), f'test{i}.jpg'))
        
        with patch.object(alpr_service, 'is_ready', return_value=True):
            with patch.object(alpr_service, 'detect_image', return_value=mock_detection_response):
                response = client.post('/api/v1/detect/batch', data={
                    'files[]': images,
                    'save_local': 'false'
                })
                
                assert response.status_code == 200
                
                data = json.loads(response.data)
                assert 'result_id' in data
                assert data['total_images'] == 3
                assert len(data['processed_images']) == 3
                # Each image produces 1 detection
                assert data['total_detections'] == 3
    
    def test_batch_skips_invalid_files(self, client, mock_detection_response, temp_upload_dir):
        """Test batch detection skips files with invalid extensions."""
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        _, buffer = cv2.imencode('.jpg', img)
        
        files = [
            (io.BytesIO(buffer.tobytes()), 'valid.jpg'),
            (io.BytesIO(b'invalid'), 'invalid.txt'),
            (io.BytesIO(buffer.tobytes()), 'valid2.jpg')
        ]
        
        with patch.object(alpr_service, 'is_ready', return_value=True):
            with patch.object(alpr_service, 'detect_image', return_value=mock_detection_response):
                response = client.post('/api/v1/detect/batch', data={
                    'files[]': files,
                    'save_local': 'false'
                })
                
                assert response.status_code == 200
                
                data = json.loads(response.data)
                # Only valid files processed
                assert data['total_images'] == 2


# ============================================
# Video Detection Tests
# ============================================

class TestVideoDetection:
    """Test video detection endpoint."""
    
    def test_video_no_file(self, client):
        """Test video detection fails when no file provided."""
        response = client.post('/api/v1/detect/video')
        assert response.status_code == 400
        
        data = json.loads(response.data)
        assert data['error'] == 'No file provided'
    
    def test_video_empty_filename(self, client, sample_video):
        """Test video detection fails with empty filename."""
        response = client.post('/api/v1/detect/video', data={
            'file': (sample_video, '')
        })
        assert response.status_code == 400
    
    def test_video_service_unavailable(self, client, sample_video):
        """Test video detection returns 503 when service unavailable."""
        with patch.object(alpr_service, 'is_ready', return_value=False):
            response = client.post('/api/v1/detect/video', data={
                'file': (sample_video, 'test.mp4')
            })
            assert response.status_code == 503
    
    def test_video_json_response(self, client, sample_video, temp_upload_dir):
        """Test video detection returns valid JSON response."""
        # Create mock video detection response
        bbox = BoundingBox(x1=100.0, y1=200.0, x2=300.0, y2=250.0)
        detections = [
            PlateDetection(
                plate_text='ABC1234',
                confidence=0.95,
                bbox=bbox,
                frame_number=i,
                track_id=1
            ) for i in range(5)
        ]
        
        mock_response = DetectionResponse(
            request_id='test-video-id',
            timestamp=datetime.now(),
            source_type='video',
            total_detections=5,
            unique_plates=1,
            detections=detections,
            processing_time_ms=5000.0
        )
        
        with patch.object(alpr_service, 'is_ready', return_value=True):
            with patch.object(alpr_service, 'detect_video', return_value=mock_response):
                response = client.post('/api/v1/detect/video', data={
                    'file': (sample_video, 'test.mp4'),
                    'skip_frames': '2',
                    'save_local': 'false'
                })
                
                assert response.status_code == 200
                
                data = json.loads(response.data)
                assert 'result_id' in data
                assert 'source_video' in data
                assert data['total_detections'] == 5
                assert data['unique_plates'] == 1
                assert 'processing_time_ms' in data
    
    def test_video_skip_frames_validation(self, client, sample_video, temp_upload_dir):
        """Test video detection validates skip_frames parameter."""
        mock_response = DetectionResponse(
            request_id='test',
            timestamp=datetime.now(),
            source_type='video',
            total_detections=0,
            unique_plates=0,
            detections=[],
            processing_time_ms=100.0
        )
        
        with patch.object(alpr_service, 'is_ready', return_value=True):
            with patch.object(alpr_service, 'detect_video', return_value=mock_response) as mock:
                # Test with invalid skip_frames (should default to 1)
                response = client.post('/api/v1/detect/video', data={
                    'file': (sample_video, 'test.mp4'),
                    'skip_frames': 'invalid',
                    'save_local': 'false'
                })
                
                assert response.status_code == 200
                # Should use default value of 1
                assert mock.call_args.kwargs.get('skip_frames', 1) >= 1


# ============================================
# Results Retrieval Tests
# ============================================

class TestResultsRetrieval:
    """Test results retrieval endpoint."""
    
    def test_results_not_found(self, client, temp_results_dir):
        """Test results retrieval returns 404 for non-existent results."""
        response = client.get('/api/v1/results/nonexistent-id')
        assert response.status_code == 404
        
        data = json.loads(response.data)
        assert data['error'] == 'Results not found'
    
    def test_results_invalid_format(self, client, temp_results_dir):
        """Test results retrieval fails with invalid format."""
        response = client.get('/api/v1/results/test-id?format=xml')
        assert response.status_code == 400
        
        data = json.loads(response.data)
        assert 'Invalid format' in data['error']
    
    def test_results_json_retrieval(self, client, temp_results_dir):
        """Test results retrieval returns JSON file."""
        # Create test result file
        result_id = 'test-result-123'
        result_file = os.path.join(temp_results_dir, f'{result_id}_20260123_120000.json')
        
        test_data = {
            'result_id': result_id,
            'timestamp': '2026-01-23T12:00:00',
            'total_detections': 1,
            'detections': [{'plate_text': 'ABC1234'}]
        }
        
        with open(result_file, 'w') as f:
            json.dump(test_data, f)
        
        response = client.get(f'/api/v1/results/{result_id}?format=json')
        assert response.status_code == 200
        assert 'application/json' in response.content_type
    
    def test_results_csv_retrieval(self, client, temp_results_dir):
        """Test results retrieval returns CSV file."""
        # Create test result file
        result_id = 'test-result-456'
        result_file = os.path.join(temp_results_dir, f'{result_id}_20260123_120000.csv')
        
        with open(result_file, 'w') as f:
            f.write('result_id,plate_text\n')
            f.write(f'{result_id},ABC1234\n')
        
        response = client.get(f'/api/v1/results/{result_id}?format=csv')
        assert response.status_code == 200
        assert 'text/csv' in response.content_type


# ============================================
# Error Handler Tests
# ============================================

class TestErrorHandlers:
    """Test error handler responses."""
    
    def test_404_endpoint(self, client):
        """Test 404 error for non-existent endpoint."""
        response = client.get('/nonexistent/endpoint')
        assert response.status_code == 404
        
        data = json.loads(response.data)
        assert data['error'] == 'Endpoint not found'
    
    def test_method_not_allowed(self, client):
        """Test method not allowed response."""
        # GET on POST-only endpoint
        response = client.get('/api/v1/detect')
        assert response.status_code == 405


# ============================================
# Input Validation Tests
# ============================================

class TestInputValidation:
    """Test input validation across endpoints."""
    
    def test_file_size_limit(self, client):
        """Test that oversized files are rejected."""
        # Create file larger than max size
        # This depends on MAX_CONTENT_LENGTH config
        # Flask handles this at request level
        pass  # Placeholder - requires specific config setup
    
    def test_special_characters_in_filename(self, client, sample_image, mock_detection_response,
                                            temp_upload_dir):
        """Test that special characters in filename are sanitized."""
        with patch.object(alpr_service, 'is_ready', return_value=True):
            with patch.object(alpr_service, 'detect_image', return_value=mock_detection_response):
                # Filename with special characters
                response = client.post('/api/v1/detect', data={
                    'file': (sample_image, '../../../etc/passwd.jpg'),
                    'save_local': 'false'
                })
                
                assert response.status_code == 200
                
                data = json.loads(response.data)
                # Filename should be sanitized (no path traversal)
                assert '..' not in data['source_image']
                assert 'etc' not in data['source_image']


# ============================================
# Concurrency Tests
# ============================================

class TestConcurrency:
    """Test concurrent request handling."""
    
    def test_concurrent_requests(self, client, sample_image, mock_detection_response,
                                  temp_upload_dir):
        """Test multiple concurrent requests are handled correctly."""
        import threading
        
        results = []
        errors = []
        
        def make_request():
            try:
                with patch.object(alpr_service, 'is_ready', return_value=True):
                    with patch.object(alpr_service, 'detect_image', return_value=mock_detection_response):
                        # Create fresh image for each request
                        img = np.zeros((100, 200, 3), dtype=np.uint8)
                        _, buffer = cv2.imencode('.jpg', img)
                        
                        response = client.post('/api/v1/detect', data={
                            'file': (io.BytesIO(buffer.tobytes()), 'test.jpg'),
                            'save_local': 'false'
                        })
                        results.append(response.status_code)
            except Exception as e:
                errors.append(str(e))
        
        # Create multiple threads
        threads = [threading.Thread(target=make_request) for _ in range(5)]
        
        # Start all threads
        for t in threads:
            t.start()
        
        # Wait for completion
        for t in threads:
            t.join()
        
        # All requests should succeed
        assert len(errors) == 0
        assert all(code == 200 for code in results)


# ============================================
# Performance Tests
# ============================================

class TestPerformance:
    """Basic performance/load tests."""
    
    def test_response_time_health_check(self, client):
        """Test health check response time."""
        import time
        
        with patch.object(alpr_service, 'is_ready', return_value=True):
            start = time.time()
            response = client.get('/health')
            elapsed = time.time() - start
            
            assert response.status_code == 200
            # Health check should be fast (< 100ms)
            assert elapsed < 0.1


# ============================================
# Integration with Laravel (Mocked)
# ============================================

class TestLaravelIntegration:
    """Test Laravel webhook integration."""
    
    def test_send_to_laravel_success(self, client, sample_image, mock_detection_response,
                                      temp_upload_dir):
        """Test successful webhook to Laravel."""
        app.config['LARAVEL_WEBHOOK_URL'] = 'http://localhost:8000/api/webhook'
        
        with patch.object(alpr_service, 'is_ready', return_value=True):
            with patch.object(alpr_service, 'detect_image', return_value=mock_detection_response):
                with patch('app.requests.post') as mock_post:
                    mock_post.return_value.status_code = 200
                    
                    response = client.post('/api/v1/detect', data={
                        'file': (sample_image, 'test.jpg'),
                        'send_laravel': 'true',
                        'save_local': 'false'
                    })
                    
                    assert response.status_code == 200
                    
                    data = json.loads(response.data)
                    assert data['sent_to_laravel'] is True
    
    def test_send_to_laravel_failure(self, client, sample_image, mock_detection_response,
                                      temp_upload_dir):
        """Test handling of Laravel webhook failure."""
        app.config['LARAVEL_WEBHOOK_URL'] = 'http://localhost:8000/api/webhook'
        
        with patch.object(alpr_service, 'is_ready', return_value=True):
            with patch.object(alpr_service, 'detect_image', return_value=mock_detection_response):
                with patch('app.requests.post') as mock_post:
                    mock_post.return_value.status_code = 500
                    mock_post.return_value.text = 'Internal Server Error'
                    
                    response = client.post('/api/v1/detect', data={
                        'file': (sample_image, 'test.jpg'),
                        'send_laravel': 'true',
                        'save_local': 'false'
                    })
                    
                    # Request should still succeed even if Laravel fails
                    assert response.status_code == 200
                    
                    data = json.loads(response.data)
                    assert data['sent_to_laravel'] is False


# ============================================
# Main Entry Point
# ============================================

if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
