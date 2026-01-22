"""
Hybrid keyframe extraction pipeline for Insights V2.

Features:
- Two-stage motion + texture confirmation
- Adaptive online thresholds (mean + k*std with optional EMA smoothing)
- Minimum temporal spacing and max keyframe cap
- In-memory keyframe buffering (no disk writes by default)
"""
from __future__ import annotations

import os
import pathlib
import time
from typing import Any, Dict, Iterable, List, Optional, TypeVar

import cv2
import numpy as np

from .adaptive_threshold import AdaptiveThresholdManager
from .stages import Stage1Motion, Stage2Texture
from ..utils.scoring import compute_video_score, CompositeScore, ClusterStatistics

# Optional tqdm support
T_iter = TypeVar("T_iter")

try:
    from tqdm import tqdm as _real_tqdm

    def _tqdm_wrapper(it: Iterable[T_iter], **kwargs) -> Iterable[T_iter]:
        return _real_tqdm(it, **kwargs)

    tqdm = _tqdm_wrapper
except ImportError:
    def _tqdm_noop(it: Iterable[T_iter], **kwargs) -> Iterable[T_iter]:
        return it

    tqdm = _tqdm_noop


def _encode_keyframe(
    frame: np.ndarray,
    cfg: Dict[str, Any],
    timestamp: float,
    label: str,
    frame_index: int,
) -> Optional[Dict[str, Any]]:
    """Encode a frame to JPEG buffer."""
    quality = int(cfg.get("jpeg_quality", 90))
    success, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        return None
    return {
        "timestamp": timestamp,
        "buffer": encoded.tobytes(),
        "content_type": "image/jpeg",
        "extension": ".jpg",
        "stage": label,
        "frame_index": frame_index,
    }


class HybridPipeline:
    """
    Hybrid motion/texture keyframe extraction pipeline.
    
    Uses a two-stage approach:
    1. Stage 1: Motion detection via frame differencing
    2. Stage 2: Texture analysis for confirmation of borderline cases
    
    Adaptive thresholds automatically adjust to video characteristics.
    """
    
    def __init__(self, cfg: Dict[str, Any]):
        """
        Initialize the pipeline.
        
        Args:
            cfg: Configuration dictionary.
        """
        self.cfg = cfg
        self.stage1 = Stage1Motion(cfg)
        self.stage2 = Stage2Texture(cfg)
        
        # Adaptive threshold setup
        adapt = cfg.get("adaptive_threshold") or {}
        
        def _g(name, default):
            return cfg.get(f"adaptive_{name}", adapt.get(name, default))
        
        self.adaptive_enabled = _g("enabled", True)
        self.adaptive = AdaptiveThresholdManager(
            window_size=_g("window_size", 300),
            k_low=_g("k_low", 1.0),
            k_high=_g("k_high", 3.0),
            min_history=_g("min_history", 30),
            default_low=cfg.get("low_motion_threshold", 5000),
            default_high=cfg.get("high_motion_threshold", 10000),
            smooth_factor=_g("smooth_factor", 0.0),
        )
        
        self.frame_metrics: List[Dict[str, float]] = []
        self.score_summary: Optional[CompositeScore] = None
        self._cluster_stats: Optional[ClusterStatistics] = None
    
    def set_cluster_context(self, cluster_stats: ClusterStatistics) -> None:
        """
        Set cluster context for context-aware scoring.
        
        Args:
            cluster_stats: Historical statistics for the cluster/camera.
        """
        self._cluster_stats = cluster_stats
    
    def run(self, cluster_context: Optional[ClusterStatistics] = None) -> List[Dict[str, Any]]:
        """
        Run the pipeline on the configured video.
        
        Args:
            cluster_context: Optional cluster statistics for context-aware scoring.
        
        Returns:
            List of keyframe dictionaries.
        """
        # Use provided context or previously set context
        if cluster_context is not None:
            self._cluster_stats = cluster_context
        
        cfg = self.cfg
        video_path = cfg["video_path"]
        
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            min_dist_frames = max(1, int(cfg.get("min_distance_seconds", 1.0) * fps))
            
            last_saved_frame = -min_dist_frames
            frame_index = 0
            results: List[Dict[str, Any]] = []
            saved_count = 0
            
            iterator = range(total) if total > 0 else iter(int, 1)
            progress = tqdm(
                iterator,
                total=total,
                disable=not cfg.get("progress_bar", True),
                desc="Extracting keyframes",
            )
            start = time.time()
            
            for _ in progress:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_index += 1
                
                # Frame stepping
                fs = cfg.get("frame_step", 1)
                if fs > 1 and (frame_index % fs) != 0:
                    continue
                
                # Optional resize
                scale = cfg.get("resize_scale", 1.0)
                if scale != 1.0:
                    frame = cv2.resize(
                        frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                    )
                
                # Convert to grayscale for analysis
                if cfg.get("force_grayscale", True):
                    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                else:
                    frame_gray = frame
                
                # Stage 1: Motion detection
                motion1, mask1 = self.stage1.process(frame_gray)
                
                # Get thresholds
                if self.adaptive_enabled:
                    low_thr, high_thr = self.adaptive.update(motion1)
                else:
                    low_thr = cfg.get("low_motion_threshold", 5000)
                    high_thr = cfg.get("high_motion_threshold", 10000)
                
                timestamp = frame_index / fps
                
                # Store metrics
                self.frame_metrics.append({
                    "timestamp": float(timestamp),
                    "motion": float(motion1),
                    "adaptive_low": float(low_thr),
                    "adaptive_high": float(high_thr),
                    "frame_index": int(frame_index),
                })
                
                # Decision logic
                if motion1 <= low_thr:
                    continue  # Skip low motion frames
                
                if motion1 >= high_thr:
                    # High motion - definitely a keyframe
                    if frame_index - last_saved_frame >= min_dist_frames:
                        record = _encode_keyframe(
                            frame, cfg, timestamp, "motion", frame_index
                        )
                        if record:
                            results.append(record)
                            last_saved_frame = frame_index
                            saved_count += 1
                            if (
                                cfg.get("max_keyframes")
                                and saved_count >= cfg["max_keyframes"]
                            ):
                                break
                    continue
                
                # Borderline - use texture confirmation
                motion2, mask2, _ = self.stage2.process(frame_gray)
                if motion2 >= high_thr and frame_index - last_saved_frame >= min_dist_frames:
                    record = _encode_keyframe(
                        frame, cfg, timestamp, "texture", frame_index
                    )
                    if record:
                        results.append(record)
                        last_saved_frame = frame_index
                        saved_count += 1
                        if (
                            cfg.get("max_keyframes")
                            and saved_count >= cfg["max_keyframes"]
                        ):
                            break
            
            elapsed = time.time() - start
            
            # Compute video score using new composite scoring
            self.score_summary = compute_video_score(
                self.frame_metrics, 
                cluster_stats=self._cluster_stats,
            )
            
            if cfg.get("verbose", True):
                video_name = pathlib.Path(video_path).stem
                score_info = f"score={self.score_summary.final_score:.3f}"
                tags_info = ", ".join(t.value for t in self.score_summary.tags[:3])
                print(
                    f"Pipeline finished for {video_name}: "
                    f"{len(results)} keyframes in {elapsed:.2f}s ({score_info}, tags=[{tags_info}])"
                )
            
            return results
            
        finally:
            cap.release()


def load_hybrid_settings(config_dir: str) -> Dict[str, Any]:
    """
    Load hybrid pipeline settings from YAML config files.
    
    Args:
        config_dir: Directory containing YAML config files.
        
    Returns:
        Merged configuration dictionary.
    """
    import yaml
    
    files = [
        os.path.join(config_dir, "base.yml"),
        os.path.join(config_dir, "stage1.yml"),
        os.path.join(config_dir, "stage2.yml"),
        os.path.join(config_dir, "adaptive.yml"),
    ]
    
    merged: Dict[str, Any] = {}
    for f in files:
        if os.path.isfile(f):
            with open(f, "r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
                merged.update(data)
    
    return merged


__all__ = ["HybridPipeline", "load_hybrid_settings"]
