#!/usr/bin/env python3
"""
License Plate Detection and Recognition - Simple Runner Script

This script provides a user-friendly interface to run the license plate
detection and recognition pipeline using YOLOv8.

Features:
- Automatic CPU fallback when CUDA is unavailable
- Clear error messages and logging
- Simple command-line interface
- Production-ready error handling

Usage:
    python run_prediction.py --model best.pt --source demo.mp4
    python run_prediction.py --model best.pt --source image.jpg
    python run_prediction.py --model best.pt --source ./images/

Requirements:
    - PyTorch (CPU or CUDA)
    - OpenCV
    - EasyOCR
    - Ultralytics YOLOv8 dependencies
"""

import argparse
import logging
import sys
import os
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def check_environment():
    """
    Check and report the runtime environment.
    
    Returns:
        dict: Environment information including device availability.
    """
    import torch
    
    env_info = {
        'python_version': sys.version.split()[0],
        'torch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    # Check for MPS (Apple Silicon)
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        env_info['mps_available'] = True
    else:
        env_info['mps_available'] = False
    
    return env_info


def print_environment_info(env_info):
    """Print environment information in a readable format."""
    logger.info("=" * 60)
    logger.info("Environment Information")
    logger.info("=" * 60)
    logger.info(f"Python Version: {env_info['python_version']}")
    logger.info(f"PyTorch Version: {env_info['torch_version']}")
    logger.info(f"CUDA Available: {env_info['cuda_available']}")
    if env_info['cuda_available']:
        logger.info(f"CUDA Version: {env_info['cuda_version']}")
    logger.info(f"MPS Available: {env_info['mps_available']}")
    logger.info(f"Selected Device: {env_info['device']}")
    logger.info("=" * 60)


def validate_inputs(model_path: str, source_path: str) -> tuple:
    """
    Validate input paths and return resolved paths.
    
    Args:
        model_path: Path to the model weights file.
        source_path: Path to input source (image, video, or directory).
    
    Returns:
        tuple: (resolved_model_path, resolved_source_path)
    
    Raises:
        FileNotFoundError: If model or source cannot be found.
    """
    # Check model file
    model = Path(model_path)
    if not model.exists():
        # Check in common locations
        common_locations = [
            Path(__file__).parent / 'ultralytics' / 'yolo' / 'v8' / 'detect' / model_path,
            Path(__file__).parent / model_path,
            Path.cwd() / model_path,
        ]
        for loc in common_locations:
            if loc.exists():
                model = loc
                break
        else:
            raise FileNotFoundError(
                f"Model file not found: {model_path}\n"
                f"Searched locations:\n" + 
                "\n".join(f"  - {loc}" for loc in common_locations)
            )
    
    # Check source
    # Handle webcam sources (numeric strings like '0', '1', etc.)
    if source_path.isdigit():
        # It's a webcam index, no need to validate as file
        return str(model.resolve()), source_path
    
    # Handle URL sources (http://, rtsp://, etc.)
    if source_path.startswith(('http://', 'https://', 'rtsp://', 'rtmp://')):
        # It's a URL, no need to validate as file
        return str(model.resolve()), source_path
    
    # For file paths, validate existence
    source = Path(source_path)
    if not source.exists():
        # Check in common locations
        common_locations = [
            Path(__file__).parent / 'ultralytics' / 'yolo' / 'v8' / 'detect' / source_path,
            Path(__file__).parent / source_path,
            Path.cwd() / source_path,
        ]
        for loc in common_locations:
            if loc.exists():
                source = loc
                break
        else:
            raise FileNotFoundError(
                f"Source not found: {source_path}\n"
                f"Searched locations:\n" + 
                "\n".join(f"  - {loc}" for loc in common_locations)
            )
    
    return str(model.resolve()), str(source.resolve())


def run_prediction(
    model: str,
    source: str,
    conf: float = 0.25,
    iou: float = 0.7,
    save: bool = True,
    save_txt: bool = False,
    save_crop: bool = False,
    show: bool = False,
    device: str = None,
    imgsz: int = 640,
):
    """
    Run license plate detection and recognition.
    
    Args:
        model: Path to model weights file.
        source: Path to input source (image, video, or directory).
        conf: Confidence threshold for detections.
        iou: IoU threshold for NMS.
        save: Save annotated results.
        save_txt: Save results to text files.
        save_crop: Save cropped detections.
        show: Display results in a window.
        device: Device to run inference on ('cpu', 'cuda', or None for auto).
        imgsz: Input image size.
    """
    import torch
    
    # Determine device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    logger.info(f"Running inference on device: {device}")
    logger.info(f"Model: {model}")
    logger.info(f"Source: {source}")
    logger.info(f"Confidence threshold: {conf}")
    logger.info(f"IoU threshold: {iou}")
    logger.info(f"Image size: {imgsz}")
    
    # Change to the project directory
    project_dir = Path(__file__).parent
    detect_dir = project_dir / 'ultralytics' / 'yolo' / 'v8' / 'detect'
    
    # Build the command arguments
    args = [
        f'model={model}',
        f'source={source}',
        f'conf={conf}',
        f'iou={iou}',
        f'device={device}',
        f'imgsz={imgsz}',
        f'save={str(save).lower()}',
        f'save_txt={str(save_txt).lower()}',
        f'save_crop={str(save_crop).lower()}',
        f'show={str(show).lower()}',
    ]
    
    # Import and run the predictor
    os.chdir(detect_dir)
    sys.path.insert(0, str(project_dir))
    
    # Temporarily override sys.argv for Hydra
    original_argv = sys.argv.copy()
    sys.argv = ['predict.py'] + args
    
    try:
        from ultralytics.yolo.v8.detect.predict import predict
        predict()
    finally:
        sys.argv = original_argv


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description='License Plate Detection and Recognition using YOLOv8',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_prediction.py --model best.pt --source demo.mp4
  python run_prediction.py --model best.pt --source image.jpg --conf 0.5
  python run_prediction.py --model best.pt --source ./images/ --save-crop
        """
    )
    
    parser.add_argument(
        '--model', '-m',
        type=str,
        default='best.pt',
        help='Path to model weights file (default: best.pt)'
    )
    
    parser.add_argument(
        '--source', '-s',
        type=str,
        default='demo.mp4',
        help='Input source: image, video, directory, or webcam (0)'
    )
    
    parser.add_argument(
        '--conf',
        type=float,
        default=0.25,
        help='Confidence threshold for detections (default: 0.25)'
    )
    
    parser.add_argument(
        '--iou',
        type=float,
        default=0.7,
        help='IoU threshold for NMS (default: 0.7)'
    )
    
    parser.add_argument(
        '--imgsz',
        type=int,
        default=640,
        help='Input image size (default: 640)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        choices=['cpu', 'cuda', '0', '1', '2', '3'],
        help='Device to run on (default: auto-detect)'
    )
    
    parser.add_argument(
        '--save',
        action='store_true',
        default=True,
        help='Save annotated results (default: True)'
    )
    
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='Do not save annotated results'
    )
    
    parser.add_argument(
        '--save-txt',
        action='store_true',
        help='Save results to text files'
    )
    
    parser.add_argument(
        '--save-crop',
        action='store_true',
        help='Save cropped detection images'
    )
    
    parser.add_argument(
        '--show',
        action='store_true',
        help='Display results in a window'
    )
    
    parser.add_argument(
        '--info',
        action='store_true',
        help='Print environment information and exit'
    )
    
    args = parser.parse_args()
    
    try:
        # Check environment
        env_info = check_environment()
        print_environment_info(env_info)
        
        if args.info:
            return 0
        
        # Validate inputs
        model_path, source_path = validate_inputs(args.model, args.source)
        
        # Determine save option
        save = args.save and not args.no_save
        
        # Run prediction
        run_prediction(
            model=model_path,
            source=source_path,
            conf=args.conf,
            iou=args.iou,
            save=save,
            save_txt=args.save_txt,
            save_crop=args.save_crop,
            show=args.show,
            device=args.device,
            imgsz=args.imgsz,
        )
        
        logger.info("Prediction completed successfully!")
        return 0
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        return 1
    except ImportError as e:
        logger.error(f"Import error - missing dependency: {e}")
        logger.error("Please ensure all dependencies are installed:")
        logger.error("  pip install -r requirements.txt")
        return 1
    except Exception as e:
        logger.error(f"An error occurred: {e}")
        logger.exception("Full traceback:")
        return 1


if __name__ == '__main__':
    sys.exit(main())