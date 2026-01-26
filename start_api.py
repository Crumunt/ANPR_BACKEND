#!/usr/bin/env python3
"""
Flask ALPR API Startup Script

This script starts the Flask API server with proper initialization.

Usage:
    python start_api.py [--port PORT] [--host HOST] [--debug]
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def check_requirements():
    """Check if all required files and directories exist."""
    errors = []
    
    # Check for model file
    model_path = os.environ.get('MODEL_PATH', 'best.pt')
    if not Path(model_path).exists():
        errors.append(f"Model file not found: {model_path}")
        logger.warning(f"Place your YOLOv8 model weights at: {model_path}")
    
    # Check for config file
    if not Path('config.py').exists():
        errors.append("Configuration file missing: config.py")
    
    # Check for alpr_service
    if not Path('alpr_service.py').exists():
        errors.append("ALPR service module missing: alpr_service.py")
    
    # Check for app.py
    if not Path('app.py').exists():
        errors.append("Flask application missing: app.py")
    
    return errors


def create_directories():
    """Create required directories if they don't exist."""
    directories = [
        os.environ.get('UPLOAD_FOLDER', 'uploads'),
        os.environ.get('RESULTS_FOLDER', 'results'),
        os.environ.get('OUTPUT_FOLDER', 'outputs'),
        'logs'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"Directory ready: {directory}")


def check_dependencies():
    """Check if required Python packages are installed."""
    missing = []
    
    try:
        import flask
    except ImportError:
        missing.append('Flask')
    
    try:
        import flask_cors
    except ImportError:
        missing.append('Flask-CORS')
    
    try:
        import torch
    except ImportError:
        missing.append('torch')
    
    try:
        import cv2
    except ImportError:
        missing.append('opencv-python')
    
    try:
        import easyocr
    except ImportError:
        missing.append('easyocr')
    
    try:
        import numpy
    except ImportError:
        missing.append('numpy')
    
    try:
        import requests
    except ImportError:
        missing.append('requests')
    
    if missing:
        logger.error(f"Missing required packages: {', '.join(missing)}")
        logger.error("Install dependencies: pip install -r requirements.txt")
        return False
    
    return True


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Start Flask ALPR API Server',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python start_api.py
  python start_api.py --port 8080
  python start_api.py --host 0.0.0.0 --port 5000 --debug
        """
    )
    
    parser.add_argument(
        '--host',
        type=str,
        default=None,
        help='Host to bind to (default: from config or 0.0.0.0)'
    )
    
    parser.add_argument(
        '--port',
        type=int,
        default=None,
        help='Port to bind to (default: from config or 5000)'
    )
    
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode'
    )
    
    args = parser.parse_args()
    
    # Print banner
    logger.info("="*60)
    logger.info(" Flask ALPR API Server ".center(60))
    logger.info("="*60)
    
    # Check requirements
    logger.info("Checking requirements...")
    errors = check_requirements()
    
    if errors:
        logger.error("Setup incomplete:")
        for error in errors:
            logger.error(f"  - {error}")
        logger.info("\nSetup instructions:")
        logger.info("1. Place your YOLOv8 model at: best.pt")
        logger.info("2. Ensure all required files are present")
        logger.info("3. Run: pip install -r requirements.txt")
        return 1
    
    # Check dependencies
    logger.info("Checking dependencies...")
    if not check_dependencies():
        return 1
    
    logger.info("All dependencies found ✓")
    
    # Create directories
    logger.info("Creating directories...")
    create_directories()
    
    # Load environment variables from .env if it exists
    env_file = Path('.env')
    if env_file.exists():
        logger.info("Loading environment from .env file")
        try:
            with open(env_file) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        key, value = line.split('=', 1)
                        os.environ.setdefault(key.strip(), value.strip())
        except Exception as e:
            logger.warning(f"Error loading .env file: {e}")
    
    # Import Flask app
    logger.info("Initializing Flask application...")
    try:
        from app import app
    except ImportError as e:
        logger.error(f"Failed to import Flask app: {e}")
        return 1
    
    # Override config with command-line arguments
    if args.host:
        os.environ['FLASK_HOST'] = args.host
    if args.port:
        os.environ['FLASK_PORT'] = str(args.port)
    if args.debug:
        os.environ['FLASK_DEBUG'] = 'true'
        app.config['DEBUG'] = True
    
    # Get final configuration
    host = os.environ.get('FLASK_HOST', '0.0.0.0')
    port = int(os.environ.get('FLASK_PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'false').lower() == 'true'
    
    # Print configuration
    logger.info("="*60)
    logger.info(" Configuration ".center(60))
    logger.info("="*60)
    logger.info(f"Host: {host}")
    logger.info(f"Port: {port}")
    logger.info(f"Debug: {debug}")
    logger.info(f"Model: {app.config.get('MODEL_PATH', 'Not configured')}")
    logger.info(f"Device: {app.config.get('DEVICE', 'Auto-detect')}")
    logger.info(f"Upload folder: {app.config.get('UPLOAD_FOLDER')}")
    logger.info(f"Results folder: {app.config.get('RESULTS_FOLDER')}")
    if app.config.get('LARAVEL_WEBHOOK_URL'):
        logger.info(f"Laravel webhook: {app.config['LARAVEL_WEBHOOK_URL']}")
    logger.info("="*60)
    
    # Start server
    logger.info("\n🚀 Starting server...")
    logger.info(f"📍 API available at: http://{host}:{port}")
    logger.info(f"📖 API docs: See API_README.md")
    logger.info("\nPress Ctrl+C to stop\n")
    
    try:
        app.run(
            host=host,
            port=port,
            debug=debug,
            use_reloader=False  # Disable auto-reload to prevent restarts during processing
        )
    except KeyboardInterrupt:
        logger.info("\n\n👋 Server stopped by user")
        return 0
    except Exception as e:
        logger.error(f"\n❌ Server error: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())
