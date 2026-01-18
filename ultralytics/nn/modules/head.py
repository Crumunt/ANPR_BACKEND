# Ultralytics YOLO 🚀, GPL-3.0 license
"""
Head modules compatibility shim.

This module provides backward compatibility for models trained with
newer ultralytics versions that use ultralytics.nn.modules.head
"""

from ultralytics.nn.modules_legacy import (
    # Head modules
    Detect,
    Segment,
    Classify,
    # Additional modules that may be referenced here
    Conv,
    DWConv,
    ConvTranspose,
    DFL,
    C2f,
    C3,
    SPPF,
    Concat,
    Proto,
    Ensemble,
)

__all__ = [
    'Detect', 'Segment', 'Classify',
    'Conv', 'DWConv', 'ConvTranspose', 'DFL', 'C2f', 'C3', 'SPPF', 'Concat', 'Proto', 'Ensemble',
]
