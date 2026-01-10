"""
Stage 1: Motion detection via frame differencing.

Computes absolute frame difference and returns motion magnitude
based on the sum of thresholded pixel differences.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np


class Stage1Motion:
    """
    Motion detection stage using frame differencing.
    
    Computes the absolute difference between consecutive frames,
    applies a threshold, and returns the sum of the difference
    as a motion metric.
    """
    
    def __init__(self, cfg: Dict[str, Any]):
        """
        Initialize Stage 1 motion detector.
        
        Args:
            cfg: Configuration dictionary.
        """
        self.cfg = cfg
        self._prev_frame: Optional[np.ndarray] = None
        self._diff_threshold = cfg.get("stage1_diff_threshold", 25)
    
    def process(self, frame: np.ndarray) -> Tuple[float, Optional[np.ndarray]]:
        """
        Process a frame and compute motion metric.
        
        Args:
            frame: Grayscale frame (2D numpy array).
            
        Returns:
            Tuple of (motion_metric, binary_mask).
        """
        if self._prev_frame is None:
            self._prev_frame = frame.copy()
            return (0.0, None)
        
        # Compute absolute difference
        diff = cv2.absdiff(frame, self._prev_frame)
        
        # Apply threshold
        _, mask = cv2.threshold(diff, self._diff_threshold, 255, cv2.THRESH_BINARY)
        
        # Compute motion metric
        motion = float(np.sum(mask))
        
        # Update previous frame
        self._prev_frame = frame.copy()
        
        return (motion, mask)
    
    def reset(self) -> None:
        """Reset the motion detector state."""
        self._prev_frame = None


__all__ = ["Stage1Motion"]
