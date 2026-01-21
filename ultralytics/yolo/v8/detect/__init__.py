# Ultralytics YOLO 🚀, GPL-3.0 license

from .predict import DetectionPredictor, predict
from .train import DetectionTrainer, train
from .val import DetectionValidator, val

# ALPR Stabilization Pipeline Components
from .alpr_pipeline import ALPRPipeline, ALPRPipelineFactory, PipelineConfig, PlateResult
from .plate_tracker import PlateTracker, TrackedPlate
from .bbox_smoother import BBoxSmoother, AdaptiveBBoxSmoother
from .temporal_voting import TemporalVoter, EditDistanceVoter
from .plate_postprocessor import PlatePostProcessor, PlateFormat
