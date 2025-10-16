from __future__ import annotations

import math
from typing import Iterable, Dict, Any, Sequence, Tuple, List

DEFAULT_CALIBRATION = 5000.0


def compute_video_score(
    frame_metrics: Sequence[Dict[str, Any]] | Iterable[Dict[str, Any]],
    *,
    calibration: float = DEFAULT_CALIBRATION,
) -> Dict[str, Any]:
    """Compute anomaly-driven video richness score from frame metrics.

    Each metric entry should expose at least:
      - motion: Stage 1 motion score for a frame (float)
      - adaptive_high: Adaptive high threshold active for that frame (float)

    Returns a dict containing aggregate statistics and the normalized score.
    """
    metrics = list(frame_metrics)
    if not metrics:
        return {
            "occurrences": 0,
            "sum_intensities": 0.0,
            "average_motion": 0.0,
            "raw_score": 0.0,
            "normalized_score": 0.0,
            "calibration": calibration,
        }

    occurrences = 0
    sum_intensities = 0.0
    sum_motion = 0.0
    frame_scores: List[Dict[str, Any]] = []

    def _intensity_and_score(motion_value: float, adaptive_high: float) -> Tuple[float, float]:
        diff = motion_value - adaptive_high
        if diff <= 0:
            return 0.0, 0.0
        intensity_val = math.log1p(diff)
        norm_denom = math.log1p(calibration) if calibration > 0 else 0.0
        if norm_denom <= 0:
            score_val = min(100.0, intensity_val * 100.0)
        else:
            score_val = (intensity_val / norm_denom) * 100.0
        score_val = max(0.0, min(100.0, score_val))
        return intensity_val, score_val

    for entry in metrics:
        motion = float(entry.get("motion", 0.0))
        adaptive_high = float(entry.get("adaptive_high", 0.0))
        sum_motion += motion
        intensity, score = _intensity_and_score(motion, adaptive_high)
        if intensity > 0:
            sum_intensities += intensity
            occurrences += 1
        frame_scores.append({
            "timestamp": entry.get("timestamp"),
            "frame_index": entry.get("frame_index"),
            "motion": motion,
            "adaptive_high": adaptive_high,
            "intensity": intensity,
            "score": score,
        })

    count = len(metrics)
    average_motion = sum_motion / count if count else 0.0
    if occurrences == 0 or sum_intensities <= 0 or average_motion <= 0:
        raw_score = 0.0
    else:
        raw_score = sum_intensities * occurrences * math.log(max(average_motion, 1e-6))

    normalized = 0.0
    if calibration > 0 and raw_score > 0:
        normalized = (raw_score / calibration) * 100.0
        normalized = max(0.0, min(100.0, normalized))

    return {
        "occurrences": occurrences,
        "sum_intensities": sum_intensities,
        "average_motion": average_motion,
        "raw_score": raw_score,
        "normalized_score": normalized,
        "calibration": calibration,
        "frame_scores": frame_scores,
    }


__all__ = ["compute_video_score", "DEFAULT_CALIBRATION"]
