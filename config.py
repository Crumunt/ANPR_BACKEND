"""
Flask Application Configuration

Configuration settings for the ALPR Flask API.
Modify these settings according to your deployment environment.

Author: GitHub Copilot
License: GPL-3.0
"""

import os
from pathlib import Path


class Config:
    """Base configuration class."""
    
    # Flask settings
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    DEBUG = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    
    # Server settings
    HOST = os.environ.get('FLASK_HOST', '0.0.0.0')
    PORT = int(os.environ.get('FLASK_PORT', 5000))
    
    # Model settings
    BASE_DIR = Path(__file__).parent
    MODEL_PATH = os.environ.get('MODEL_PATH') or str(BASE_DIR / 'ultralytics' / 'yolo' / 'v8' / 'detect' / 'best.pt')
    DEVICE = os.environ.get('DEVICE', None)  # None for auto-detect, 'cpu' or 'cuda'
    
    # Detection settings
    CONF_THRESHOLD = float(os.environ.get('CONF_THRESHOLD', 0.25))
    IOU_THRESHOLD = float(os.environ.get('IOU_THRESHOLD', 0.7))
    
    # File upload settings
    UPLOAD_FOLDER = os.environ.get('UPLOAD_FOLDER') or str(BASE_DIR / 'uploads')
    RESULTS_FOLDER = os.environ.get('RESULTS_FOLDER') or str(BASE_DIR / 'results')
    OUTPUT_FOLDER = os.environ.get('OUTPUT_FOLDER') or str(BASE_DIR / 'outputs')
    
    MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100MB max file size
    
    ALLOWED_EXTENSIONS = {
        'png', 'jpg', 'jpeg', 'bmp', 'webp', 'tiff',  # Images
        'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'      # Videos
    }
    
    # Laravel integration settings
    LARAVEL_WEBHOOK_URL = os.environ.get('LARAVEL_WEBHOOK_URL', '')
    LARAVEL_TIMEOUT = int(os.environ.get('LARAVEL_TIMEOUT', 30))  # seconds
    
    # Logging settings
    LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')
    LOG_FILE = os.environ.get('LOG_FILE') or str(BASE_DIR / 'logs' / 'app.log')


class DevelopmentConfig(Config):
    """Development configuration."""
    DEBUG = True
    

class ProductionConfig(Config):
    """Production configuration."""
    DEBUG = False


class TestingConfig(Config):
    """Testing configuration."""
    TESTING = True
    DEBUG = True


# Configuration dictionary
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}
