#!/usr/bin/env python3
"""
Flask API for License Plate Detection and Recognition

This Flask application provides REST API endpoints for license plate detection
and recognition using YOLOv8. Results can be returned in JSON or CSV format
and sent to a Laravel application or saved locally.

Features:
- Single image upload detection
- Batch image processing
- Video processing
- JSON and CSV response formats
- Local storage for testing
- Laravel integration via webhooks
- Health check endpoint

API Endpoints:
    GET  /health              - Health check
    POST /api/v1/detect       - Single image detection
    POST /api/v1/detect/batch - Batch image detection
    POST /api/v1/detect/video - Video processing
    GET  /api/v1/results/{id} - Retrieve stored results

Author: GitHub Copilot
License: GPL-3.0
"""

import os
import csv
import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from io import StringIO

from flask import Flask, request, jsonify, send_file, Response, g
from flask_cors import CORS
from werkzeug.utils import secure_filename
import requests

# Use refactored modules with proper security and unified data models
from alpr_service_refactored import (
    ALPRService, ServiceConfig, 
    ALPRServiceError, ProcessingError, InputValidationError
)
from config_refactored import get_config, DevelopmentConfig
from models import PlateDetection, DetectionResponse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Initialize Flask app with environment-aware configuration
Config = get_config()
app = Flask(__name__)
app.config.from_object(Config)

# Initialize config (creates directories, validates paths)
Config.init_app(app)

# Configure CORS with specific origins (not wide-open)
CORS(app, origins=app.config.get('CORS_ORIGINS', ['http://localhost:8000']),
     supports_credentials=app.config.get('CORS_ALLOW_CREDENTIALS', True))

# Initialize ALPR Service with refactored config
service_config = ServiceConfig(
    model_path=app.config['MODEL_PATH'],
    device=app.config.get('DEVICE'),
    conf_threshold=app.config['CONF_THRESHOLD'],
    iou_threshold=app.config['IOU_THRESHOLD'],
    enable_pipeline=app.config.get('ALPR_PIPELINE_ENABLED', True),
    enable_duplicate_prevention=app.config.get('ALPR_ENABLE_DUPLICATE_PREVENTION', True),
    frame_skip=app.config.get('ALPR_FRAME_SKIP', 1),
    save_debug_images=app.config.get('ALPR_SAVE_DEBUG_IMAGES', False)
)

try:
    alpr_service = ALPRService(service_config)
except Exception as e:
    logger.error(f"Failed to initialize ALPR service: {e}")
    alpr_service = None  # Service will be unavailable

# Ensure required directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)


def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def save_results_locally(results: List[PlateDetection], result_id: str, format: str = 'json') -> str:
    """
    Save detection results to local storage.
    
    Args:
        results: List of PlateDetection results
        result_id: Unique identifier for this result set
        format: Output format ('json' or 'csv')
    
    Returns:
        Path to saved file
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    if format == 'json':
        filename = f"{result_id}_{timestamp}.json"
        filepath = os.path.join(app.config['RESULTS_FOLDER'], filename)
        
        data = {
            'result_id': result_id,
            'timestamp': datetime.now().isoformat(),
            'total_detections': len(results),
            'detections': [r.to_dict() for r in results]
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
            
    elif format == 'csv':
        filename = f"{result_id}_{timestamp}.csv"
        filepath = os.path.join(app.config['RESULTS_FOLDER'], filename)
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'result_id', 'timestamp', 'plate_text', 'confidence',
                'bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2',
                'source_path', 'frame_number', 'track_id', 'is_finalized'
            ])
            writer.writeheader()
            
            for result in results:
                bbox = result.bbox
                writer.writerow({
                    'result_id': result_id,
                    'timestamp': result.timestamp.isoformat() if result.timestamp else '',
                    'plate_text': result.plate_text,
                    'confidence': result.confidence,
                    'bbox_x1': bbox.x1 if bbox else '',
                    'bbox_y1': bbox.y1 if bbox else '',
                    'bbox_x2': bbox.x2 if bbox else '',
                    'bbox_y2': bbox.y2 if bbox else '',
                    'source_path': result.source_path or '',
                    'frame_number': result.frame_number or '',
                    'track_id': result.track_id or '',
                    'is_finalized': result.is_finalized
                })
    
    logger.info(f"Results saved locally: {filepath}")
    return filepath


def send_to_laravel(results: List[PlateDetection], format: str = 'json', 
                   camera_id: str = None, gate_type: str = None, location: str = None) -> bool:
    """
    Send detection results to Laravel application.
    
    Args:
        results: List of PlateDetection results
        format: Output format ('json' or 'csv')
        camera_id: Camera identifier
        gate_type: Type of gate (entrance, exit, etc.)
        location: Location/name of the gate
    
    Returns:
        True if successful, False otherwise
    """
    if not app.config.get('LARAVEL_WEBHOOK_URL'):
        logger.warning("Laravel webhook URL not configured")
        return False
    
    try:
        if format == 'json':
            payload = {
                'timestamp': datetime.now().isoformat(),
                'total_detections': len(results),
                'camera_id': camera_id,
                'gate_type': gate_type,
                'location': location,
                'detections': [r.to_dict() for r in results]
            }
            
            response = requests.post(
                app.config['LARAVEL_WEBHOOK_URL'],
                json=payload,
                headers={'Content-Type': 'application/json'},
                timeout=app.config['LARAVEL_TIMEOUT'],
                verify=app.config.get('LARAVEL_VERIFY_SSL', True)
            )
            
        elif format == 'csv':
            # Create CSV string
            output = StringIO()
            writer = csv.DictWriter(output, fieldnames=[
                'timestamp', 'plate_text', 'confidence',
                'bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2',
                'source_path', 'frame_number', 'track_id'
            ])
            writer.writeheader()
            
            for result in results:
                bbox = result.bbox
                writer.writerow({
                    'timestamp': result.timestamp.isoformat() if result.timestamp else '',
                    'plate_text': result.plate_text,
                    'confidence': result.confidence,
                    'bbox_x1': bbox.x1 if bbox else '',
                    'bbox_y1': bbox.y1 if bbox else '',
                    'bbox_x2': bbox.x2 if bbox else '',
                    'bbox_y2': bbox.y2 if bbox else '',
                    'source_path': result.source_path or '',
                    'frame_number': result.frame_number or '',
                    'track_id': result.track_id or ''
                })
            
            csv_content = output.getvalue()
            
            response = requests.post(
                app.config['LARAVEL_WEBHOOK_URL'],
                data=csv_content,
                headers={'Content-Type': 'text/csv'},
                timeout=app.config['LARAVEL_TIMEOUT'],
                verify=app.config.get('LARAVEL_VERIFY_SSL', True)
            )
        
        if response.status_code in [200, 201]:
            logger.info(f"Successfully sent results to Laravel: {response.status_code}")
            return True
        else:
            logger.error(f"Laravel webhook failed: {response.status_code} - {response.text}")
            return False
            
    except requests.exceptions.RequestException as e:
        logger.error(f"Error sending to Laravel: {e}")
        return False


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    service_ready = alpr_service is not None and alpr_service.is_ready()
    return jsonify({
        'status': 'healthy' if service_ready else 'degraded',
        'service': 'ALPR API',
        'version': '2.0.0',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': service_ready,
        'device': app.config.get('DEVICE', 'auto'),
        'pipeline_enabled': app.config.get('ALPR_PIPELINE_ENABLED', True),
        'rate_limiting': app.config.get('RATELIMIT_ENABLED', False)
    }), 200 if service_ready else 503


@app.route('/api/v1/detect', methods=['POST'])
def detect_single():
    """
    Detect license plates in a single image.
    
    Request:
        - file: Image file (multipart/form-data)
        - format: Response format ('json' or 'csv'), default 'json'
        - save_local: Save to local storage (boolean), default True
        - send_laravel: Send to Laravel (boolean), default False
        - save_image: Save annotated image (boolean), default True
    
    Response:
        JSON or CSV with detection results
    """
    # Check if service is available
    if alpr_service is None or not alpr_service.is_ready():
        return jsonify({'error': 'ALPR service not available'}), 503
    
    # Check if file is present
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({
            'error': 'Invalid file type',
            'allowed_types': list(app.config['ALLOWED_EXTENSIONS'])
        }), 400
    
    # Get request parameters
    response_format = request.form.get('format', 'json').lower()
    save_local = request.form.get('save_local', 'true').lower() == 'true'
    send_laravel = request.form.get('send_laravel', 'false').lower() == 'true'
    save_image = request.form.get('save_image', 'true').lower() == 'true'
    camera_id = request.form.get('camera_id', None)
    gate_type = request.form.get('gate_type', None)
    location = request.form.get('location', None)
    
    if response_format not in ['json', 'csv']:
        return jsonify({'error': 'Invalid format. Use "json" or "csv"'}), 400
    
    try:
        # Generate unique ID
        result_id = str(uuid.uuid4())
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        saved_filename = f"{result_id}_{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], saved_filename)
        file.save(filepath)
        
        logger.info(f"Processing image: {saved_filename}")
        
        # Process image using refactored service (returns DetectionResponse)
        detection_response = alpr_service.detect_image(
            image_path=filepath,
            request_id=result_id,
            save_annotated=save_image
        )
        results = detection_response.detections
        
        # Save locally if requested
        saved_filepath = None
        if save_local:
            saved_filepath = save_results_locally(results, result_id, response_format)
        
        # Send to Laravel if requested
        laravel_sent = False
        if send_laravel:
            laravel_sent = send_to_laravel(results, response_format, camera_id, gate_type, location)
        
        # Prepare response
        if response_format == 'json':
            response_data = {
                'result_id': result_id,
                'timestamp': detection_response.timestamp.isoformat(),
                'source_image': saved_filename,
                'total_detections': detection_response.total_detections,
                'unique_plates': detection_response.unique_plates,
                'processing_time_ms': detection_response.processing_time_ms,
                'detections': [r.to_dict() for r in results],
                'saved_locally': save_local,
                'local_file': saved_filepath if save_local else None,
                'sent_to_laravel': laravel_sent
            }
            return jsonify(response_data), 200
        
        elif response_format == 'csv':
            output = StringIO()
            writer = csv.DictWriter(output, fieldnames=[
                'result_id', 'timestamp', 'plate_text', 'confidence',
                'bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2', 'source_image', 'track_id'
            ])
            writer.writeheader()
            
            for result in results:
                bbox = result.bbox
                writer.writerow({
                    'result_id': result_id,
                    'timestamp': result.timestamp.isoformat() if result.timestamp else '',
                    'plate_text': result.plate_text,
                    'confidence': result.confidence,
                    'bbox_x1': bbox.x1 if bbox else '',
                    'bbox_y1': bbox.y1 if bbox else '',
                    'bbox_x2': bbox.x2 if bbox else '',
                    'bbox_y2': bbox.y2 if bbox else '',
                    'source_image': saved_filename,
                    'track_id': result.track_id or ''
                })
            
            return Response(
                output.getvalue(),
                mimetype='text/csv',
                headers={
                    'Content-Disposition': f'attachment; filename={result_id}_results.csv'
                }
            ), 200
    
    except InputValidationError as e:
        return jsonify({'error': 'Validation error', 'message': str(e)}), 400
    except ProcessingError as e:
        logger.error(f"Processing error: {e}", exc_info=True)
        return jsonify({'error': 'Processing failed', 'message': str(e)}), 500
    except Exception as e:
        logger.error(f"Error processing image: {e}", exc_info=True)
        return jsonify({
            'error': 'Processing failed',
            'message': str(e)
        }), 500


@app.route('/api/v1/detect/batch', methods=['POST'])
def detect_batch():
    """
    Detect license plates in multiple images.
    
    Request:
        - files[]: Multiple image files (multipart/form-data)
        - format: Response format ('json' or 'csv'), default 'json'
        - save_local: Save to local storage (boolean), default True
        - send_laravel: Send to Laravel (boolean), default False
        - camera_id: Camera identifier (optional)
        - gate_type: Gate type (entrance/exit, optional)
        - location: Gate location (optional)
    
    Response:
        JSON or CSV with batch detection results
    """
    # Check if service is available
    if alpr_service is None or not alpr_service.is_ready():
        return jsonify({'error': 'ALPR service not available'}), 503
    
    if 'files[]' not in request.files:
        return jsonify({'error': 'No files provided'}), 400
    
    files = request.files.getlist('files[]')
    
    if len(files) == 0:
        return jsonify({'error': 'No files selected'}), 400
    
    # Get request parameters
    response_format = request.form.get('format', 'json').lower()
    save_local = request.form.get('save_local', 'true').lower() == 'true'
    send_laravel = request.form.get('send_laravel', 'false').lower() == 'true'
    camera_id = request.form.get('camera_id', None)
    gate_type = request.form.get('gate_type', None)
    location = request.form.get('location', None)
    
    if response_format not in ['json', 'csv']:
        return jsonify({'error': 'Invalid format. Use "json" or "csv"'}), 400
    
    try:
        result_id = str(uuid.uuid4())
        all_results: List[PlateDetection] = []
        processed_files = []
        total_processing_time = 0.0
        
        for file in files:
            if file.filename == '' or not allowed_file(file.filename):
                continue
            
            # Save uploaded file
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            saved_filename = f"{result_id}_{timestamp}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], saved_filename)
            file.save(filepath)
            
            logger.info(f"Processing batch image: {saved_filename}")
            
            # Process image using refactored service
            detection_response = alpr_service.detect_image(
                image_path=filepath,
                request_id=f"{result_id}_{len(processed_files)}",
                save_annotated=False
            )
            
            # Update source path in results for traceability
            for detection in detection_response.detections:
                detection.source_path = saved_filename
            
            all_results.extend(detection_response.detections)
            processed_files.append(saved_filename)
            total_processing_time += detection_response.processing_time_ms or 0
        
        # Calculate unique plates
        unique_plates = len(set(r.plate_text for r in all_results if r.plate_text != 'UNREADABLE'))
        
        # Save locally if requested
        saved_filepath = None
        if save_local:
            saved_filepath = save_results_locally(all_results, result_id, response_format)
        
        # Send to Laravel if requested
        laravel_sent = False
        if send_laravel:
            laravel_sent = send_to_laravel(all_results, response_format, camera_id, gate_type, location)
        
        # Prepare response
        if response_format == 'json':
            response_data = {
                'result_id': result_id,
                'timestamp': datetime.now().isoformat(),
                'total_images': len(processed_files),
                'processed_images': processed_files,
                'total_detections': len(all_results),
                'unique_plates': unique_plates,
                'processing_time_ms': round(total_processing_time, 2),
                'detections': [r.to_dict() for r in all_results],
                'saved_locally': save_local,
                'local_file': saved_filepath if save_local else None,
                'sent_to_laravel': laravel_sent
            }
            return jsonify(response_data), 200
        
        elif response_format == 'csv':
            output = StringIO()
            writer = csv.DictWriter(output, fieldnames=[
                'result_id', 'timestamp', 'plate_text', 'confidence',
                'bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2', 'source_image', 'track_id'
            ])
            writer.writeheader()
            
            for result in all_results:
                bbox = result.bbox
                writer.writerow({
                    'result_id': result_id,
                    'timestamp': result.timestamp.isoformat() if result.timestamp else '',
                    'plate_text': result.plate_text,
                    'confidence': result.confidence,
                    'bbox_x1': bbox.x1 if bbox else '',
                    'bbox_y1': bbox.y1 if bbox else '',
                    'bbox_x2': bbox.x2 if bbox else '',
                    'bbox_y2': bbox.y2 if bbox else '',
                    'source_image': result.source_path or '',
                    'track_id': result.track_id or ''
                })
            
            return Response(
                output.getvalue(),
                mimetype='text/csv',
                headers={
                    'Content-Disposition': f'attachment; filename={result_id}_batch_results.csv'
                }
            ), 200
    
    except InputValidationError as e:
        return jsonify({'error': 'Validation error', 'message': str(e)}), 400
    except ProcessingError as e:
        logger.error(f"Processing error: {e}", exc_info=True)
        return jsonify({'error': 'Batch processing failed', 'message': str(e)}), 500
    except Exception as e:
        logger.error(f"Error processing batch: {e}", exc_info=True)
        return jsonify({
            'error': 'Batch processing failed',
            'message': str(e)
        }), 500


@app.route('/api/v1/detect/video', methods=['POST'])
def detect_video():
    """
    Detect license plates in a video file.
    
    Request:
        - file: Video file (multipart/form-data)
        - format: Response format ('json' or 'csv'), default 'json'
        - save_local: Save to local storage (boolean), default True
        - send_laravel: Send to Laravel (boolean), default False
        - skip_frames: Process every Nth frame (int), default 1
    
    Response:
        JSON or CSV with video detection results
    """
    # Check if service is available
    if alpr_service is None or not alpr_service.is_ready():
        return jsonify({'error': 'ALPR service not available'}), 503
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Validate video file extension
    if not allowed_file(file.filename):
        return jsonify({
            'error': 'Invalid file type',
            'allowed_types': list(app.config.get('ALLOWED_VIDEO_EXTENSIONS', ['mp4', 'avi', 'mov', 'mkv']))
        }), 400
    
    # Get request parameters
    response_format = request.form.get('format', 'json').lower()
    save_local = request.form.get('save_local', 'true').lower() == 'true'
    send_laravel = request.form.get('send_laravel', 'false').lower() == 'true'
    
    # Validate skip_frames parameter
    try:
        skip_frames = int(request.form.get('skip_frames', 1))
        if skip_frames < 1:
            skip_frames = 1
    except ValueError:
        skip_frames = 1
    
    if response_format not in ['json', 'csv']:
        return jsonify({'error': 'Invalid format. Use "json" or "csv"'}), 400
    
    try:
        result_id = str(uuid.uuid4())
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        saved_filename = f"{result_id}_{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], saved_filename)
        file.save(filepath)
        
        logger.info(f"Processing video: {saved_filename}")
        
        # Process video using refactored service
        detection_response = alpr_service.detect_video(
            video_path=filepath,
            request_id=result_id,
            skip_frames=skip_frames
        )
        results = detection_response.detections
        
        # Save locally if requested
        saved_filepath = None
        if save_local:
            saved_filepath = save_results_locally(results, result_id, response_format)
        
        # Send to Laravel if requested
        laravel_sent = False
        if send_laravel:
            laravel_sent = send_to_laravel(results, response_format)
        
        # Prepare response
        if response_format == 'json':
            response_data = {
                'result_id': result_id,
                'timestamp': detection_response.timestamp.isoformat(),
                'source_video': saved_filename,
                'total_detections': detection_response.total_detections,
                'unique_plates': detection_response.unique_plates,
                'processing_time_ms': detection_response.processing_time_ms,
                'detections': [r.to_dict() for r in results],
                'saved_locally': save_local,
                'local_file': saved_filepath if save_local else None,
                'sent_to_laravel': laravel_sent
            }
            return jsonify(response_data), 200
        
        elif response_format == 'csv':
            output = StringIO()
            writer = csv.DictWriter(output, fieldnames=[
                'result_id', 'timestamp', 'frame_number', 'plate_text', 'confidence',
                'bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2', 'source_video', 'track_id'
            ])
            writer.writeheader()
            
            for result in results:
                bbox = result.bbox
                writer.writerow({
                    'result_id': result_id,
                    'timestamp': result.timestamp.isoformat() if result.timestamp else '',
                    'frame_number': result.frame_number or '',
                    'plate_text': result.plate_text,
                    'confidence': result.confidence,
                    'bbox_x1': bbox.x1 if bbox else '',
                    'bbox_y1': bbox.y1 if bbox else '',
                    'bbox_x2': bbox.x2 if bbox else '',
                    'bbox_y2': bbox.y2 if bbox else '',
                    'source_video': saved_filename,
                    'track_id': result.track_id or ''
                })
            
            return Response(
                output.getvalue(),
                mimetype='text/csv',
                headers={
                    'Content-Disposition': f'attachment; filename={result_id}_video_results.csv'
                }
            ), 200
    
    except InputValidationError as e:
        return jsonify({'error': 'Validation error', 'message': str(e)}), 400
    except ProcessingError as e:
        logger.error(f"Processing error: {e}", exc_info=True)
        return jsonify({'error': 'Video processing failed', 'message': str(e)}), 500
    except Exception as e:
        logger.error(f"Error processing video: {e}", exc_info=True)
        return jsonify({
            'error': 'Video processing failed',
            'message': str(e)
        }), 500


@app.route('/api/v1/results/<result_id>', methods=['GET'])
def get_results(result_id):
    """
    Retrieve previously saved results.
    
    Args:
        result_id: UUID of the result set
    
    Query Parameters:
        format: Response format ('json' or 'csv')
    
    Response:
        Saved results in requested format
    """
    response_format = request.args.get('format', 'json').lower()
    
    if response_format not in ['json', 'csv']:
        return jsonify({'error': 'Invalid format. Use "json" or "csv"'}), 400
    
    # Search for result file
    results_dir = Path(app.config['RESULTS_FOLDER'])
    pattern = f"{result_id}_*.{response_format}"
    
    matching_files = list(results_dir.glob(pattern))
    
    if not matching_files:
        return jsonify({'error': 'Results not found'}), 404
    
    # Return the most recent file if multiple exist
    result_file = max(matching_files, key=lambda p: p.stat().st_mtime)
    
    if response_format == 'json':
        return send_file(result_file, mimetype='application/json')
    else:
        return send_file(
            result_file,
            mimetype='text/csv',
            as_attachment=True,
            download_name=f'{result_id}_results.csv'
        )


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    logger.error(f"Internal error: {error}", exc_info=True)
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    logger.info("Starting ALPR Flask API...")
    logger.info(f"Model: {app.config['MODEL_PATH']}")
    logger.info(f"Device: {app.config['DEVICE']}")
    logger.info(f"Upload folder: {app.config['UPLOAD_FOLDER']}")
    logger.info(f"Results folder: {app.config['RESULTS_FOLDER']}")
    
    app.run(
        host=app.config['HOST'],
        port=app.config['PORT'],
        debug=app.config['DEBUG']
    )
