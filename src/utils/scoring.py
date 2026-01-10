"""
Video scoring utilities for Insights V2.

Computes quality/activity scores for videos based on frame metrics.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

# Default calibration constant for score normalization
DEFAULT_CALIBRATION = 0.0001


def compute_video_score(
    frame_metrics: List[Dict[str, Any]],
    calibration: float = DEFAULT_CALIBRATION,
) -> Dict[str, Any]:
    """
    Compute video score from frame metrics.
    
    Args:
        frame_metrics: List of frame metric dicts with 'motion', 'timestamp', etc.
        calibration: Calibration constant for score normalization.
        
    Returns:
        Score summary dict with normalized_score, frame_scores, and statistics.
    """
    if not frame_metrics:
        return {
            "normalized_score": 0.0,
            "raw_score": 0.0,
            "frame_scores": [],
            "calibration": calibration,
            "statistics": {},
        }
    
    # Extract motion values
    motions = []
    timestamps = []
    frame_indices = []
    
    for fm in frame_metrics:
        motion = fm.get("motion")
        if motion is not None:
            motions.append(float(motion))
            timestamps.append(fm.get("timestamp", 0.0))
            frame_indices.append(fm.get("frame_index", 0))
    
    if not motions:
        return {
            "normalized_score": 0.0,
            "raw_score": 0.0,
            "frame_scores": [],
            "calibration": calibration,
            "statistics": {},
        }
    
    arr = np.array(motions)
    
    # Compute statistics
    mean_motion = float(np.mean(arr))
    std_motion = float(np.std(arr))
    max_motion = float(np.max(arr))
    min_motion = float(np.min(arr))
    
    # Raw score is mean motion
    raw_score = mean_motion
    
    # Normalize score using calibration
    # This maps raw score to a 0-1 range using a sigmoid-like function
    normalized_score = 1.0 / (1.0 + np.exp(-calibration * raw_score))
    normalized_score = float(normalized_score)
    
    # Compute per-frame scores
    frame_scores = []
    for i, (motion, ts, idx) in enumerate(zip(motions, timestamps, frame_indices)):
        frame_normalized = 1.0 / (1.0 + np.exp(-calibration * motion))
        frame_scores.append({
            "frame_index": idx,
            "timestamp": ts,
            "motion": motion,
            "score": float(frame_normalized),
        })
    
    return {
        "normalized_score": normalized_score,
        "raw_score": raw_score,
        "frame_scores": frame_scores,
        "calibration": calibration,
        "statistics": {
            "mean": mean_motion,
            "std": std_motion,
            "max": max_motion,
            "min": min_motion,
            "count": len(motions),
        },
    }


__all__ = ["compute_video_score", "DEFAULT_CALIBRATION"]
