# Keyframe Extraction Module

Hybrid motion/texture-based keyframe extraction from video files.

## Overview

This module extracts significant keyframes from videos using a two-stage approach:

1. **Stage 1 (Motion)**: Detects frame differences using absolute differencing
2. **Stage 2 (Texture)**: Confirms borderline cases using gradient/texture analysis

Adaptive thresholds automatically adjust to video characteristics.

## Pipeline Flow

```
Video → Frame Decode → Grayscale → Stage 1 Motion
                                       │
                        ┌──────────────┼──────────────┐
                        │              │              │
                        ▼              ▼              ▼
                   Low Motion    Borderline      High Motion
                   (skip)        (Stage 2)       (keyframe)
                                     │
                                     ▼
                              Texture Check
                                     │
                              ┌──────┴──────┐
                              │             │
                              ▼             ▼
                          Confirm       Reject
                         (keyframe)     (skip)
```

## Usage

### Simple Extraction

```python
from src.keyframes import extract_keyframes

keyframes = extract_keyframes("video.mp4")

for kf in keyframes:
    print(f"Frame {kf['frame_index']} at {kf['timestamp']}s")
    # kf['buffer'] contains JPEG bytes
```

### With Metrics

```python
from src.keyframes import extract_keyframes_with_metrics

keyframes, metrics, summary = extract_keyframes_with_metrics("video.mp4")

print(f"Extracted {len(keyframes)} keyframes")
print(f"Video score: {summary['normalized_score']}")
```

### Custom Configuration

```python
from src.keyframes import extract_keyframes

config = {
    "max_keyframes": 50,
    "min_distance_seconds": 2.0,
    "low_motion_threshold": 3000,
    "high_motion_threshold": 8000,
    "jpeg_quality": 85,
}

keyframes = extract_keyframes("video.mp4", config=config)
```

## Configuration Options

| Option | Default | Description |
|--------|---------|-------------|
| `max_keyframes` | 100 | Maximum keyframes to extract |
| `min_distance_seconds` | 1.0 | Minimum time between keyframes |
| `low_motion_threshold` | 5000 | Below this = skip frame |
| `high_motion_threshold` | 10000 | Above this = definite keyframe |
| `jpeg_quality` | 90 | Output JPEG quality (1-100) |
| `frame_step` | 1 | Process every Nth frame |
| `resize_scale` | 1.0 | Resize factor for processing |
| `force_grayscale` | True | Convert to grayscale for analysis |
| `adaptive_enabled` | True | Use adaptive thresholds |

## Adaptive Thresholds

When enabled, thresholds automatically adjust based on video content:

```
low_threshold = mean + k_low * std
high_threshold = mean + k_high * std
```

Where `mean` and `std` are computed over a sliding window of recent motion values.

### Adaptive Options

| Option | Default | Description |
|--------|---------|-------------|
| `adaptive_enabled` | True | Enable adaptive thresholds |
| `adaptive_window_size` | 300 | Frames in sliding window |
| `adaptive_k_low` | 1.0 | Low threshold multiplier |
| `adaptive_k_high` | 3.0 | High threshold multiplier |
| `adaptive_min_history` | 30 | Min frames before adaptive kicks in |
| `adaptive_smooth_factor` | 0.0 | EMA smoothing (0 = none) |

## Keyframe Output Format

Each keyframe is a dictionary:

```python
{
    "timestamp": 5.2,        # Seconds into video
    "buffer": b"...",        # JPEG-encoded image bytes
    "content_type": "image/jpeg",
    "extension": ".jpg",
    "stage": "motion",       # or "texture"
    "frame_index": 156,      # Original frame number
}
```

## Stage Details

### Stage 1: Motion Detection

- Computes absolute difference between consecutive frames
- Applies binary threshold to difference image
- Sums thresholded pixels as motion metric
- Fast, catches obvious motion

### Stage 2: Texture Analysis

- Computes Sobel gradient magnitude
- Compares texture maps between frames
- Used for borderline motion cases
- Catches texture changes without large motion
