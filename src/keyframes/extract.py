"""
Keyframe extraction interface for Insights V2.

Provides the main API for extracting keyframes from video files using
the hybrid motion/texture detection pipeline.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

from .hybrid_pipeline import HybridPipeline, load_hybrid_settings

# Global context storage for pipeline results
_PIPELINE_CONTEXT: Dict[str, Dict[str, Any]] = {}


def _store_context(video_path: str, pipeline: HybridPipeline) -> None:
    """Store pipeline context for later retrieval."""
    context = {
        "frame_metrics": list(pipeline.frame_metrics),
        "score_summary": pipeline.score_summary,
    }
    norm = os.path.abspath(video_path)
    _PIPELINE_CONTEXT[video_path] = context
    _PIPELINE_CONTEXT[norm] = context


def get_pipeline_context(video_path: str) -> Optional[Dict[str, Any]]:
    """
    Retrieve stored pipeline context for a video.
    
    Args:
        video_path: Path to the video file.
        
    Returns:
        Dict containing frame_metrics and score_summary, or None if not found.
    """
    return (
        _PIPELINE_CONTEXT.get(video_path)
        or _PIPELINE_CONTEXT.get(os.path.abspath(video_path))
    )


def _get_default_config() -> Dict[str, Any]:
    """Get default configuration for keyframe extraction."""
    return {
        # Stage 1: Motion detection
        "low_motion_threshold": 5000,
        "high_motion_threshold": 10000,
        
        # Stage 2: Texture analysis
        "texture_threshold": 0.3,
        
        # Adaptive thresholds
        "adaptive_enabled": True,
        "adaptive_window_size": 300,
        "adaptive_k_low": 1.0,
        "adaptive_k_high": 3.0,
        "adaptive_min_history": 30,
        "adaptive_smooth_factor": 0.0,
        
        # Output settings
        "jpeg_quality": 90,
        "output_dir": "./output",
        
        # Processing settings
        "frame_step": 1,
        "resize_scale": 1.0,
        "force_grayscale": True,
        "min_distance_seconds": 1.0,
        "max_keyframes": 100,
        
        # Display settings
        "progress_bar": True,
        "verbose": True,
        
        # Scoring
        "scoring_calibration": 0.0001,
    }


def _run_pipeline(
    video_path: str,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], HybridPipeline]:
    """
    Run the hybrid pipeline on a video.
    
    Args:
        video_path: Path to the video file.
        config: Optional configuration overrides.
        
    Returns:
        Tuple of (keyframes list, pipeline instance).
    """
    cfg = _get_default_config()
    if config:
        cfg.update(config)
    cfg["video_path"] = video_path
    
    pipeline = HybridPipeline(cfg)
    keyframes = pipeline.run()
    _store_context(video_path, pipeline)
    
    return keyframes, pipeline


def extract_keyframes(
    video_path: str,
    config: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Extract keyframes from a video file.
    
    Args:
        video_path: Path to the video file.
        config: Optional configuration overrides.
        
    Returns:
        List of keyframe dictionaries with buffer, timestamp, etc.
    """
    keyframes, _ = _run_pipeline(video_path, config=config)
    return keyframes


def extract_keyframes_with_metrics(
    video_path: str,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Extract keyframes with frame metrics and scoring summary.
    
    Args:
        video_path: Path to the video file.
        config: Optional configuration overrides.
        
    Returns:
        Tuple of (keyframes, frame_metrics, score_summary).
    """
    keyframes, pipeline = _run_pipeline(video_path, config=config)
    return keyframes, list(pipeline.frame_metrics), pipeline.score_summary


__all__ = [
    "extract_keyframes",
    "extract_keyframes_with_metrics",
    "get_pipeline_context",
]
