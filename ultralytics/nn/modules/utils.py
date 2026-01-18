# Ultralytics YOLO 🚀, GPL-3.0 license
"""
Utility modules compatibility shim.

This module provides backward compatibility for models trained with
newer ultralytics versions that use ultralytics.nn.modules.utils
"""

from ultralytics.nn.modules_legacy import (
    DFL,
    Concat,
    ChannelAttention,
    SpatialAttention,
    CBAM,
)

__all__ = ['DFL', 'Concat', 'ChannelAttention', 'SpatialAttention', 'CBAM']
