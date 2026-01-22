"""
Video scoring utilities for Insights V2.

Computes significance scores for videos based on frame metrics.
Shifted from Activity-based (how many pixels moved?) to Significance-based
(did something unusual happen?).

Metrics:
- Peak-to-Noise Ratio: Peak motion vs background noise
- Burst Density: Percentage of video with motion above adaptive threshold
- Anomaly Z-Score: Deviation from cluster/camera historical baseline
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class SignificanceTag(str, Enum):
    """Auto-generated significance tags."""
    HIGH_INTENSITY = "high_intensity"
    SUDDEN_BURST = "sudden_burst"
    SUSTAINED_ACTIVITY = "sustained_activity"
    ISOLATED_EVENT = "isolated_event"
    BACKGROUND_NOISE = "background_noise"
    PATTERN_SHIFT = "pattern_shift"
    ANOMALOUS = "anomalous"
    NORMAL = "normal"
    QUIET = "quiet"


@dataclass
class ScoreComponents:
    """Breakdown of scoring components."""
    
    peak_to_noise_ratio: float = 0.0
    """Peak motion (95th percentile) / median noise. Higher = more distinct events."""
    
    burst_density: float = 0.0
    """Percentage of frames exceeding adaptive high threshold. 0.0-1.0."""
    
    anomaly_z_score: float = 0.0
    """Standard deviations from cluster/camera historical mean. Can be negative."""
    
    raw_peak: float = 0.0
    """95th percentile motion value."""
    
    noise_floor: float = 0.0
    """Median motion (background noise)."""
    
    mean_motion: float = 0.0
    """Average motion across all frames."""
    
    frames_above_threshold: int = 0
    """Count of frames exceeding adaptive high threshold."""
    
    total_frames: int = 0
    """Total frames analyzed."""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "peak_to_noise_ratio": self.peak_to_noise_ratio,
            "burst_density": self.burst_density,
            "anomaly_z_score": self.anomaly_z_score,
            "raw_peak": self.raw_peak,
            "noise_floor": self.noise_floor,
            "mean_motion": self.mean_motion,
            "frames_above_threshold": self.frames_above_threshold,
            "total_frames": self.total_frames,
        }


@dataclass
class CompositeScore:
    """
    Composite video significance score.
    
    Replaces simple float score with rich context.
    """
    
    final_score: float = 0.0
    """Normalized priority score 0.0-1.0."""
    
    components: ScoreComponents = field(default_factory=ScoreComponents)
    """Breakdown of scoring factors."""
    
    tags: List[SignificanceTag] = field(default_factory=list)
    """Auto-generated significance labels."""
    
    confidence: float = 1.0
    """Confidence in score (0.0-1.0). Lower if insufficient data."""
    
    cluster_context_used: bool = False
    """Whether cluster statistics were available for Z-score calculation."""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "final_score": self.final_score,
            "components": self.components.to_dict(),
            "tags": [t.value for t in self.tags],
            "confidence": self.confidence,
            "cluster_context_used": self.cluster_context_used,
        }
    
    @property
    def is_significant(self) -> bool:
        """Check if video has significant content."""
        return self.final_score >= 0.5 or SignificanceTag.ANOMALOUS in self.tags


@dataclass
class ClusterStatistics:
    """Historical statistics for a cluster/camera combination."""
    
    cluster_id: str = ""
    camera_id: Optional[str] = None
    historical_mean: float = 0.0
    historical_std: float = 1.0
    sample_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "camera_id": self.camera_id,
            "historical_mean": self.historical_mean,
            "historical_std": self.historical_std,
            "sample_count": self.sample_count,
        }


# Weight configuration for final score calculation
SCORE_WEIGHTS = {
    "peak_to_noise": 0.4,
    "burst_density": 0.35,
    "anomaly_z_score": 0.25,
}

# Thresholds for tag generation
TAG_THRESHOLDS = {
    "high_intensity_peak": 3.0,      # Peak-to-noise ratio
    "sudden_burst_density": 0.1,     # Burst density
    "sustained_density": 0.3,        # High sustained activity
    "anomaly_z_threshold": 2.0,      # Z-score for anomaly
    "quiet_peak": 1.2,               # Low peak-to-noise
    "quiet_burst": 0.02,             # Very low burst density
}


def _sigmoid(x: float, k: float = 1.0) -> float:
    """Apply sigmoid function for bounded 0-1 normalization."""
    return 1.0 / (1.0 + math.exp(-k * x))


def _calculate_peak_to_noise(motions: np.ndarray) -> Tuple[float, float, float]:
    """
    Calculate peak-to-noise ratio.
    
    Returns:
        Tuple of (ratio, peak_95th, median_noise)
    """
    if len(motions) == 0:
        return 0.0, 0.0, 0.0
    
    peak_95th = float(np.percentile(motions, 95))
    median_noise = float(np.median(motions))
    
    # Avoid division by zero - use small epsilon
    if median_noise < 1.0:
        median_noise = 1.0
    
    ratio = peak_95th / median_noise
    return ratio, peak_95th, median_noise


def _calculate_burst_density(
    frame_metrics: List[Dict[str, Any]],
) -> Tuple[float, int]:
    """
    Calculate burst density - percentage of frames exceeding adaptive high threshold.
    
    Returns:
        Tuple of (density_ratio, frames_above_count)
    """
    if not frame_metrics:
        return 0.0, 0
    
    frames_above = 0
    total = 0
    
    for fm in frame_metrics:
        motion = fm.get("motion")
        adaptive_high = fm.get("adaptive_high")
        
        if motion is not None:
            total += 1
            # Use adaptive threshold if available, else use a default
            threshold = adaptive_high if adaptive_high is not None else 10000
            if motion >= threshold:
                frames_above += 1
    
    if total == 0:
        return 0.0, 0
    
    return frames_above / total, frames_above


def _calculate_anomaly_z_score(
    mean_motion: float,
    cluster_stats: Optional[ClusterStatistics],
) -> float:
    """
    Calculate anomaly Z-score based on cluster/camera historical statistics.
    
    Returns:
        Z-score (standard deviations from mean). Positive = above average.
    """
    if cluster_stats is None or cluster_stats.sample_count < 5:
        return 0.0
    
    if cluster_stats.historical_std < 0.001:
        return 0.0
    
    z_score = (mean_motion - cluster_stats.historical_mean) / cluster_stats.historical_std
    return z_score


def _generate_tags(components: ScoreComponents) -> List[SignificanceTag]:
    """Generate significance tags based on score components."""
    tags = []
    
    # Peak-based tags
    if components.peak_to_noise_ratio >= TAG_THRESHOLDS["high_intensity_peak"]:
        tags.append(SignificanceTag.HIGH_INTENSITY)
    
    # Burst-based tags
    burst = components.burst_density
    if burst >= TAG_THRESHOLDS["sustained_density"]:
        tags.append(SignificanceTag.SUSTAINED_ACTIVITY)
    elif burst >= TAG_THRESHOLDS["sudden_burst_density"] and burst < TAG_THRESHOLDS["sustained_density"]:
        # High peak but low burst = sudden isolated event
        if components.peak_to_noise_ratio >= TAG_THRESHOLDS["high_intensity_peak"]:
            tags.append(SignificanceTag.SUDDEN_BURST)
            tags.append(SignificanceTag.ISOLATED_EVENT)
    
    # Anomaly tags
    if abs(components.anomaly_z_score) >= TAG_THRESHOLDS["anomaly_z_threshold"]:
        tags.append(SignificanceTag.ANOMALOUS)
        if components.anomaly_z_score > 0:
            tags.append(SignificanceTag.PATTERN_SHIFT)
    
    # Quiet/normal tags
    if (components.peak_to_noise_ratio < TAG_THRESHOLDS["quiet_peak"] and 
        components.burst_density < TAG_THRESHOLDS["quiet_burst"]):
        tags.append(SignificanceTag.QUIET)
        tags.append(SignificanceTag.BACKGROUND_NOISE)
    elif not tags:
        tags.append(SignificanceTag.NORMAL)
    
    return tags


def compute_video_score(
    frame_metrics: List[Dict[str, Any]],
    cluster_stats: Optional[ClusterStatistics] = None,
    calibration: float = 0.5,
) -> CompositeScore:
    """
    Compute composite video significance score from frame metrics.
    
    Args:
        frame_metrics: List of frame metric dicts with 'motion', 'timestamp',
                      'adaptive_high' (optional), etc.
        cluster_stats: Optional historical statistics for context-aware scoring.
        calibration: Sigmoid steepness factor for final normalization.
        
    Returns:
        CompositeScore with final_score, components, and tags.
    """
    if not frame_metrics:
        return CompositeScore(
            final_score=0.0,
            components=ScoreComponents(),
            tags=[SignificanceTag.QUIET],
            confidence=0.0,
        )
    
    # Extract motion values
    motions = []
    for fm in frame_metrics:
        motion = fm.get("motion")
        if motion is not None:
            motions.append(float(motion))
    
    if not motions:
        return CompositeScore(
            final_score=0.0,
            components=ScoreComponents(),
            tags=[SignificanceTag.QUIET],
            confidence=0.0,
        )
    
    arr = np.array(motions)
    
    # Step A: Calculate noise floor and peak-to-noise ratio
    peak_to_noise, raw_peak, noise_floor = _calculate_peak_to_noise(arr)
    
    # Step B: Calculate burst density
    burst_density, frames_above = _calculate_burst_density(frame_metrics)
    
    # Step C: Calculate contextual Z-score if stats available
    mean_motion = float(np.mean(arr))
    anomaly_z = _calculate_anomaly_z_score(mean_motion, cluster_stats)
    
    # Build components
    components = ScoreComponents(
        peak_to_noise_ratio=peak_to_noise,
        burst_density=burst_density,
        anomaly_z_score=anomaly_z,
        raw_peak=raw_peak,
        noise_floor=noise_floor,
        mean_motion=mean_motion,
        frames_above_threshold=frames_above,
        total_frames=len(motions),
    )
    
    # Step D: Normalize and combine into final score using sigmoid
    # Normalize each component to roughly 0-1 range before combining
    norm_peak = min(1.0, peak_to_noise / 5.0)  # 5.0 = "very high" peak ratio
    norm_burst = burst_density  # Already 0-1
    norm_anomaly = _sigmoid(anomaly_z, k=0.5)  # Map Z-score to 0-1
    
    # Weighted combination
    weighted_sum = (
        SCORE_WEIGHTS["peak_to_noise"] * norm_peak +
        SCORE_WEIGHTS["burst_density"] * norm_burst +
        SCORE_WEIGHTS["anomaly_z_score"] * norm_anomaly
    )
    
    # Apply final sigmoid for smooth 0-1 output
    # Shift so 0.5 input gives ~0.5 output
    final_score = _sigmoid(weighted_sum - 0.5, k=calibration * 4.0)
    final_score = float(max(0.0, min(1.0, final_score)))
    
    # Generate tags
    tags = _generate_tags(components)
    
    # Calculate confidence based on data quality
    confidence = 1.0
    if len(motions) < 30:
        confidence *= 0.7  # Low frame count
    if cluster_stats is None or cluster_stats.sample_count < 5:
        confidence *= 0.9  # No contextual baseline
    
    return CompositeScore(
        final_score=final_score,
        components=components,
        tags=tags,
        confidence=confidence,
        cluster_context_used=(cluster_stats is not None and cluster_stats.sample_count >= 5),
    )


# Legacy compatibility wrapper
def compute_video_score_legacy(
    frame_metrics: List[Dict[str, Any]],
    calibration: float = 0.0001,
) -> Dict[str, Any]:
    """
    Legacy scoring function for backward compatibility.
    
    Returns dict format compatible with existing code.
    """
    composite = compute_video_score(frame_metrics, calibration=calibration)
    
    # Build legacy format
    motions = [fm.get("motion", 0) for fm in frame_metrics if fm.get("motion") is not None]
    
    frame_scores = []
    for fm in frame_metrics:
        motion = fm.get("motion")
        if motion is not None:
            frame_scores.append({
                "frame_index": fm.get("frame_index", 0),
                "timestamp": fm.get("timestamp", 0.0),
                "motion": motion,
                "score": min(1.0, motion / 10000.0),  # Simple normalization
            })
    
    return {
        "normalized_score": composite.final_score,
        "raw_score": composite.components.mean_motion,
        "frame_scores": frame_scores,
        "calibration": calibration,
        "statistics": {
            "mean": composite.components.mean_motion,
            "std": float(np.std(motions)) if motions else 0.0,
            "max": composite.components.raw_peak,
            "min": float(np.min(motions)) if motions else 0.0,
            "count": len(motions),
        },
        # New fields
        "composite_score": composite.to_dict(),
    }


__all__ = [
    "compute_video_score",
    "compute_video_score_legacy",
    "CompositeScore",
    "ScoreComponents",
    "ClusterStatistics",
    "SignificanceTag",
    "SCORE_WEIGHTS",
]

