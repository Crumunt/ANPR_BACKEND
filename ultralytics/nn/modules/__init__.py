# Ultralytics YOLO 🚀, GPL-3.0 license
"""
Compatibility shim for models trained with newer ultralytics versions.

This package structure allows loading models that were saved with the
modular ultralytics.nn.modules package structure (conv, block, head, etc.)
while using the older single-file modules.py structure.
"""

# Direct imports from the renamed legacy module (now modules_legacy.py)
# This enables compatibility with models trained on newer ultralytics versions

from ultralytics.nn.modules_legacy import (
    # Functions
    autopad,
    # Convolution modules
    Conv,
    DWConv,
    DWConvTranspose2d,
    ConvTranspose,
    GhostConv,
    Focus,
    # Core blocks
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
    # Attention modules
    ChannelAttention,
    SpatialAttention,
    CBAM,
    # Transformer modules
    TransformerLayer,
    TransformerBlock,
    # Detection/Segmentation heads
    DFL,
    Detect,
    Segment,
    Classify,
    # Utility modules
    Concat,
    AutoShape,
    Detections,
    Proto,
    Ensemble,
)

# Make all imports available
__all__ = [
    'autopad',
    'Conv', 'DWConv', 'DWConvTranspose2d', 'ConvTranspose', 'GhostConv', 'Focus',
    'Bottleneck', 'BottleneckCSP', 'C1', 'C2', 'C2f', 'C3', 'C3x', 'C3TR', 'C3Ghost',
    'GhostBottleneck', 'SPP', 'SPPF',
    'ChannelAttention', 'SpatialAttention', 'CBAM',
    'TransformerLayer', 'TransformerBlock',
    'DFL', 'Detect', 'Segment', 'Classify',
    'Concat', 'AutoShape', 'Detections', 'Proto', 'Ensemble',
]
