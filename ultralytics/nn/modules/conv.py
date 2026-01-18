# Ultralytics YOLO 🚀, GPL-3.0 license
"""
Convolution modules compatibility shim.

This module provides backward compatibility for models trained with
newer ultralytics versions that use ultralytics.nn.modules.conv
"""

from ultralytics.nn.modules_legacy import (
    # Core conv modules
    Conv,
    DWConv,
    DWConvTranspose2d,
    ConvTranspose,
    GhostConv,
    Focus,
    autopad,
    # Additional modules that may be referenced here
    Concat,
    DFL,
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
    ChannelAttention,
    SpatialAttention,
    CBAM,
    TransformerLayer,
    TransformerBlock,
    Detect,
    Segment,
    Classify,
    Proto,
    Ensemble,
)

__all__ = [
    'Conv', 'DWConv', 'DWConvTranspose2d', 'ConvTranspose', 'GhostConv', 'Focus', 'autopad',
    'Concat', 'DFL', 'Bottleneck', 'BottleneckCSP', 'C1', 'C2', 'C2f', 'C3', 'C3x', 'C3TR',
    'C3Ghost', 'GhostBottleneck', 'SPP', 'SPPF', 'ChannelAttention', 'SpatialAttention', 'CBAM',
    'TransformerLayer', 'TransformerBlock', 'Detect', 'Segment', 'Classify', 'Proto', 'Ensemble',
]
