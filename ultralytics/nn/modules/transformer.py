# Ultralytics YOLO 🚀, GPL-3.0 license
"""
Transformer modules compatibility shim.

This module provides backward compatibility for models trained with
newer ultralytics versions that use ultralytics.nn.modules.transformer
"""

from ultralytics.nn.modules_legacy import (
    TransformerLayer,
    TransformerBlock,
)

__all__ = ['TransformerLayer', 'TransformerBlock']
