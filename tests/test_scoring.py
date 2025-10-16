from __future__ import annotations

from src.preprocessing.scoring import compute_video_score, DEFAULT_CALIBRATION

def test_compute_video_score_empty_metrics():
    summary = compute_video_score([])
    assert summary["occurrences"] == 0
    assert summary["sum_intensities"] == 0.0
    assert summary["normalized_score"] == 0.0


def test_compute_video_score_with_anomalies():
    metrics = [
        {"motion": 2500.0, "adaptive_high": 1500.0},
        {"motion": 800.0, "adaptive_high": 1200.0},
        {"motion": 3100.0, "adaptive_high": 2000.0},
    ]
    summary = compute_video_score(metrics, calibration=DEFAULT_CALIBRATION)
    assert summary["occurrences"] == 2
    assert summary["sum_intensities"] > 0
    assert 0.0 <= summary["normalized_score"] <= 100.0
    assert len(summary["frame_scores"]) == len(metrics)
    assert summary["frame_scores"][0]["score"] >= 0.0
