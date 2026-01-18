# Ultralytics YOLO 🚀, GPL-3.0 license
"""
Block modules compatibility shim.

This module provides backward compatibility for models trained with
newer ultralytics versions that use ultralytics.nn.modules.block
"""

from ultralytics.nn.modules_legacy import (
    # Block modules
    Bottleneck,
    BottleneckCSP,
    C1,
    C2,
    C2f,
    C3,
    C3x,
    C3TR,
    C3Ghost,
    GhostBottleneck,
    SPP,
    SPPF,
    Proto,
    # Additional modules that may be referenced here
    Conv,
    DWConv,
    ConvTranspose,
    GhostConv,
    Focus,
    Concat,
    DFL,
    Detect,
    Segment,
    Classify,
    Ensemble,
)

__all__ = [
    'Bottleneck', 'BottleneckCSP', 'C1', 'C2', 'C2f', 'C3', 'C3x', 'C3TR',
    'C3Ghost', 'GhostBottleneck', 'SPP', 'SPPF', 'Proto',
    'Conv', 'DWConv', 'ConvTranspose', 'GhostConv', 'Focus', 'Concat', 'DFL',
    'Detect', 'Segment', 'Classify', 'Ensemble',
]
