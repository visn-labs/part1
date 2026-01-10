"""
Stage 2: Texture analysis for keyframe confirmation.

Uses Local Binary Patterns (LBP) or gradient-based texture analysis
to confirm keyframe candidates from Stage 1.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np


class Stage2Texture:
    """
    Texture analysis stage using gradient/edge information.
    
    Provides secondary confirmation for borderline keyframe candidates
    by analyzing texture content changes.
    """
    
    def __init__(self, cfg: Dict[str, Any]):
        """
        Initialize Stage 2 texture analyzer.
        
        Args:
            cfg: Configuration dictionary.
        """
        self.cfg = cfg
        self._prev_texture: Optional[np.ndarray] = None
        self._sobel_ksize = cfg.get("stage2_sobel_ksize", 3)
    
    def _compute_texture(self, frame: np.ndarray) -> np.ndarray:
        """
        Compute texture descriptor using Sobel gradients.
        
        Args:
            frame: Grayscale frame.
            
        Returns:
            Texture magnitude map.
        """
        # Compute Sobel gradients
        grad_x = cv2.Sobel(frame, cv2.CV_64F, 1, 0, ksize=self._sobel_ksize)
        grad_y = cv2.Sobel(frame, cv2.CV_64F, 0, 1, ksize=self._sobel_ksize)
        
        # Compute gradient magnitude
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        return magnitude
    
    def process(
        self, frame: np.ndarray
    ) -> Tuple[float, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Process a frame and compute texture change metric.
        
        Args:
            frame: Grayscale frame (2D numpy array).
            
        Returns:
            Tuple of (texture_metric, binary_mask, texture_map).
        """
        texture = self._compute_texture(frame)
        
        if self._prev_texture is None:
            self._prev_texture = texture.copy()
            return (0.0, None, texture)
        
        # Compute texture difference
        diff = np.abs(texture - self._prev_texture)
        
        # Threshold for significant texture changes
        threshold = self.cfg.get("stage2_texture_threshold", 30.0)
        mask = (diff > threshold).astype(np.uint8) * 255
        
        # Compute metric
        metric = float(np.sum(diff))
        
        # Update previous texture
        self._prev_texture = texture.copy()
        
        return (metric, mask, texture)
    
    def reset(self) -> None:
        """Reset the texture analyzer state."""
        self._prev_texture = None


__all__ = ["Stage2Texture"]
