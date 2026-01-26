"""
Flask Application Configuration (Refactored)

SECURITY FIXES APPLIED:
- Secrets loaded from environment only (no defaults)
- Proper validation of file paths
- Separate dev/prod configs
- Input size limits
- Logging configuration

Author: GitHub Copilot (Refactored)
License: GPL-3.0
"""

import os
import secrets
from pathlib import Path
from typing import Set


def get_secret_key() -> str:
    """
    Get secret key from environment or generate new one.
    
    WARNING: In production, SECRET_KEY MUST be set in environment!
    """
    key = os.environ.get('SECRET_KEY')
    if not key:
        if os.environ.get('FLASK_ENV') == 'production':
            raise ValueError(
                "SECRET_KEY must be set in environment for production! "
                "Generate one with: python -c 'import secrets; print(secrets.token_hex(32))'"
            )
        # Development only - generate random key
        key = secrets.token_hex(32)
        print(f"WARNING: Using generated SECRET_KEY for development: {key}")
    return key


def validate_path(path_str: str, must_exist: bool = False) -> Path:
    """
    Validate and return Path object.
    
    Args:
        path_str: Path string
        must_exist: Whether path must already exist
        
    Returns:
        Validated Path object
        
    Raises:
        ValueError: If validation fails
    """
    if not path_str:
        raise ValueError("Path cannot be empty")
    
    path = Path(path_str).resolve()
    
    if must_exist and not path.exists():
        raise ValueError(f"Required path does not exist: {path}")
    
    return path


class BaseConfig:
    """Base configuration with security defaults."""
    
    # Flask settings
    SECRET_KEY = get_secret_key()
    DEBUG = False
    TESTING = False
    
    # Security settings
    SESSION_COOKIE_SECURE = True  # HTTPS only
    SESSION_COOKIE_HTTPONLY = True  # No JavaScript access
    SESSION_COOKIE_SAMESITE = 'Lax'  # CSRF protection
    PERMANENT_SESSION_LIFETIME = 3600  # 1 hour
    
    # Server settings
    HOST = os.environ.get('FLASK_HOST', '127.0.0.1')  # localhost by default
    PORT = int(os.environ.get('FLASK_PORT', 5000))
    
    # Model settings
    BASE_DIR = Path(__file__).parent
    MODEL_PATH = os.environ.get('MODEL_PATH') or str(BASE_DIR / 'best.pt')
    DEVICE = os.environ.get('DEVICE')  # None for auto-detect
    
    # Detection settings with validation
    CONF_THRESHOLD = float(os.environ.get('CONF_THRESHOLD', 0.25))
    IOU_THRESHOLD = float(os.environ.get('IOU_THRESHOLD', 0.7))
    
    # Validate thresholds
    if not 0 <= CONF_THRESHOLD <= 1:
        raise ValueError(f"Invalid CONF_THRESHOLD: {CONF_THRESHOLD}")
    if not 0 <= IOU_THRESHOLD <= 1:
        raise ValueError(f"Invalid IOU_THRESHOLD: {IOU_THRESHOLD}")
    
    # File upload settings with strict limits
    UPLOAD_FOLDER = os.environ.get('UPLOAD_FOLDER') or str(BASE_DIR / 'uploads')
    RESULTS_FOLDER = os.environ.get('RESULTS_FOLDER') or str(BASE_DIR / 'results')
    OUTPUT_FOLDER = os.environ.get('OUTPUT_FOLDER') or str(BASE_DIR / 'outputs')
    
    # Security: File size limits
    MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100MB max file size
    MAX_IMAGE_SIZE = 50 * 1024 * 1024  # 50MB max image
    MAX_VIDEO_SIZE = 500 * 1024 * 1024  # 500MB max video
    
    # Security: Allowed file extensions (strict whitelist)
    ALLOWED_IMAGE_EXTENSIONS: Set[str] = {
        'png', 'jpg', 'jpeg', 'bmp', 'webp'
    }
    ALLOWED_VIDEO_EXTENSIONS: Set[str] = {
        'mp4', 'avi', 'mov', 'mkv'
    }
    ALLOWED_EXTENSIONS: Set[str] = ALLOWED_IMAGE_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS
    
    # Security: File cleanup settings
    TEMP_FILE_MAX_AGE = 3600  # Delete temp files older than 1 hour
    AUTO_CLEANUP_ENABLED = True
    
    # Rate limiting settings
    RATELIMIT_ENABLED = True
    RATELIMIT_DEFAULT = "100 per hour"  # Global rate limit
    RATELIMIT_STORAGE_URL = os.environ.get('REDIS_URL', 'memory://')
    
    # Per-endpoint rate limits
    RATELIMIT_DETECT_SINGLE = "30 per minute"
    RATELIMIT_DETECT_BATCH = "10 per minute"
    RATELIMIT_DETECT_VIDEO = "5 per minute"
    
    # Laravel integration settings (optional)
    LARAVEL_WEBHOOK_URL = os.environ.get('LARAVEL_WEBHOOK_URL', '')
    LARAVEL_TIMEOUT = int(os.environ.get('LARAVEL_TIMEOUT', 30))
    LARAVEL_VERIFY_SSL = os.environ.get('LARAVEL_VERIFY_SSL', 'true').lower() == 'true'
    
    # Logging settings
    LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')
    LOG_FILE = os.environ.get('LOG_FILE') or str(BASE_DIR / 'logs' / 'app.log')
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - [%(request_id)s] - %(message)s'
    LOG_MAX_BYTES = 10 * 1024 * 1024  # 10MB
    LOG_BACKUP_COUNT = 5
    
    # ALPR Pipeline settings
    ALPR_PIPELINE_ENABLED = os.environ.get('ALPR_PIPELINE_ENABLED', 'true').lower() == 'true'
    ALPR_FRAME_SKIP = int(os.environ.get('ALPR_FRAME_SKIP', 1))
    ALPR_ENABLE_DUPLICATE_PREVENTION = True
    ALPR_SAVE_DEBUG_IMAGES = os.environ.get('ALPR_SAVE_DEBUG_IMAGES', 'false').lower() == 'true'
    
    # Request tracking
    REQUEST_ID_HEADER = 'X-Request-ID'
    
    # CORS settings (for Laravel integration)
    CORS_ORIGINS = os.environ.get('CORS_ORIGINS', 'http://localhost:8000').split(',')
    CORS_ALLOW_CREDENTIALS = True
    
    @classmethod
    def init_app(cls, app):
        """Initialize application with this config."""
        # Create required directories
        for folder in [cls.UPLOAD_FOLDER, cls.RESULTS_FOLDER, cls.OUTPUT_FOLDER]:
            Path(folder).mkdir(parents=True, exist_ok=True)
        
        # Validate model path
        if not Path(cls.MODEL_PATH).exists():
            print(f"WARNING: Model file not found: {cls.MODEL_PATH}")
            print("Please download model weights with: gdown <google-drive-url>")


class DevelopmentConfig(BaseConfig):
    """Development configuration with debugging enabled."""
    DEBUG = True
    SESSION_COOKIE_SECURE = False  # Allow HTTP in dev
    HOST = '0.0.0.0'  # Listen on all interfaces
    
    # Relaxed rate limits for development
    RATELIMIT_ENABLED = False
    
    # Enable debug features
    ALPR_SAVE_DEBUG_IMAGES = True
    
    @classmethod
    def init_app(cls, app):
        """Initialize development app."""
        super().init_app(app)
        print("=" * 60)
        print("DEVELOPMENT MODE - DO NOT USE IN PRODUCTION")
        print("=" * 60)


class ProductionConfig(BaseConfig):
    """Production configuration with strict security."""
    DEBUG = False
    TESTING = False
    
    # Force HTTPS for cookies
    SESSION_COOKIE_SECURE = True
    
    # Strict rate limiting
    RATELIMIT_ENABLED = True
    RATELIMIT_DEFAULT = "100 per hour"
    
    # Disable debug features
    ALPR_SAVE_DEBUG_IMAGES = False
    
    @classmethod
    def init_app(cls, app):
        """Initialize production app with strict checks."""
        super().init_app(app)
        
        # Production must have secret key set
        if 'SECRET_KEY' not in os.environ:
            raise RuntimeError(
                "SECRET_KEY environment variable must be set in production! "
                "Generate with: python -c 'import secrets; print(secrets.token_hex(32))'"
            )
        
        # Strict host binding (no 0.0.0.0)
        if cls.HOST == '0.0.0.0':
            raise RuntimeError(
                "Do not bind to 0.0.0.0 in production! "
                "Set FLASK_HOST to specific IP address."
            )
        
        # Validate all paths exist
        try:
            validate_path(cls.MODEL_PATH, must_exist=True)
        except ValueError as e:
            raise RuntimeError(f"Production startup failed: {e}")
        
        print("=" * 60)
        print("PRODUCTION MODE")
        print(f"Host: {cls.HOST}:{cls.PORT}")
        print(f"Rate limiting: {cls.RATELIMIT_ENABLED}")
        print(f"HTTPS cookies: {cls.SESSION_COOKIE_SECURE}")
        print("=" * 60)


class TestingConfig(BaseConfig):
    """Testing configuration."""
    TESTING = True
    DEBUG = True
    SESSION_COOKIE_SECURE = False
    
    # Use in-memory storage for testing
    RATELIMIT_ENABLED = False
    
    # Small file limits for testing
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10MB
    
    # Temporary directories
    import tempfile
    temp_base = Path(tempfile.gettempdir()) / 'alpr_test'
    UPLOAD_FOLDER = str(temp_base / 'uploads')
    RESULTS_FOLDER = str(temp_base / 'results')
    OUTPUT_FOLDER = str(temp_base / 'outputs')


# Configuration dictionary
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}


def get_config(env: str = None) -> type:
    """
    Get configuration class for environment.
    
    Args:
        env: Environment name (development/production/testing)
            If None, reads from FLASK_ENV environment variable
    
    Returns:
        Configuration class
    """
    if env is None:
        env = os.environ.get('FLASK_ENV', 'development')
    
    return config.get(env, config['default'])
