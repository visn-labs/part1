"""
Adaptive threshold manager for keyframe extraction.

Dynamically adjusts motion thresholds based on running statistics
to adapt to varying video characteristics.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Tuple

import numpy as np


class AdaptiveThresholdManager:
    """
    Manages adaptive thresholds for motion detection.
    
    Uses a sliding window of motion values to compute mean and standard
    deviation, then derives low/high thresholds as:
        low = mean + k_low * std
        high = mean + k_high * std
    
    Supports optional EMA smoothing for threshold stability.
    """
    
    def __init__(
        self,
        window_size: int = 300,
        k_low: float = 1.0,
        k_high: float = 3.0,
        min_history: int = 30,
        default_low: float = 5000,
        default_high: float = 10000,
        smooth_factor: float = 0.0,
    ):
        """
        Initialize the adaptive threshold manager.
        
        Args:
            window_size: Size of the sliding window for statistics.
            k_low: Multiplier for low threshold (mean + k_low * std).
            k_high: Multiplier for high threshold (mean + k_high * std).
            min_history: Minimum samples before adaptive kicks in.
            default_low: Default low threshold before adaptive.
            default_high: Default high threshold before adaptive.
            smooth_factor: EMA smoothing factor (0 = no smoothing, 0-1).
        """
        self.window_size = window_size
        self.k_low = k_low
        self.k_high = k_high
        self.min_history = min_history
        self.default_low = default_low
        self.default_high = default_high
        self.smooth_factor = smooth_factor
        
        self._history: Deque[float] = deque(maxlen=window_size)
        self._smooth_low = default_low
        self._smooth_high = default_high
    
    def update(self, motion_value: float) -> Tuple[float, float]:
        """
        Update history and return current thresholds.
        
        Args:
            motion_value: Current frame's motion metric.
            
        Returns:
            Tuple of (low_threshold, high_threshold).
        """
        self._history.append(motion_value)
        
        if len(self._history) < self.min_history:
            return (self.default_low, self.default_high)
        
        # Compute statistics
        arr = np.array(self._history)
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        
        # Compute raw thresholds
        raw_low = mean + self.k_low * std
        raw_high = mean + self.k_high * std
        
        # Ensure minimum separation
        if raw_high <= raw_low:
            raw_high = raw_low * 1.5
        
        # Apply smoothing if enabled
        if self.smooth_factor > 0:
            alpha = self.smooth_factor
            self._smooth_low = alpha * self._smooth_low + (1 - alpha) * raw_low
            self._smooth_high = alpha * self._smooth_high + (1 - alpha) * raw_high
            return (self._smooth_low, self._smooth_high)
        
        return (raw_low, raw_high)
    
    def reset(self) -> None:
        """Reset the history and smoothed values."""
        self._history.clear()
        self._smooth_low = self.default_low
        self._smooth_high = self.default_high
    
    @property
    def sample_count(self) -> int:
        """Number of samples in history."""
        return len(self._history)
    
    def get_statistics(self) -> dict:
        """Get current statistics."""
        if not self._history:
            return {
                "count": 0,
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
            }
        
        arr = np.array(self._history)
        return {
            "count": len(arr),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }


__all__ = ["AdaptiveThresholdManager"]
