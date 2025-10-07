# Hybrid Keyframe Extraction (v1)

This module ports the full hybrid pipeline from v0 with:
1. Stage 1 fast foreground motion (MOG2 + optional morphology)
2. Stage 2 texture confirmation (LBP + second MOG2)
3. Adaptive online thresholds (mean + k*std with EMA smoothing)
4. Per‑video output directories and optional mask artifacts
5. Minimum temporal spacing + max keyframe cap

All tuning lives in YAML files under `config/` (no request-time overrides). The only runtime injection is the `video_path` you supply to `extract_keyframes`.

## Config Files (Merged Order)
1. `base.yml`
2. `stage1.yml`
3. `stage2.yml`
4. `debug.yml`
5. (optional) `streaming.yml` future overrides

Later files override earlier keys. This mirrors v0 merge semantics.

## Key Parameters (Highlights)
- frame_step: sample every Nth frame for speed.
- resize_scale: spatial downscale factor before analysis.
- min_distance_seconds: spacing to suppress near-duplicates.
- low_motion_threshold / high_motion_threshold: gating for Stage 1 (also defaults for adaptive).
- adaptive_*: window_size, min_history, k_low, k_high, smooth_factor.
- morphology: apply_morphology + morph_kernel_size.
- lbp.radius / lbp.points: texture granularity for Stage 2.
- mog_color / mog_texture: independent background subtractor configs.
- save_debug_masks + mask_output_dir: optional diagnostic artifacts.
- max_keyframes: safety cap (0 = unlimited).

## Adaptive Threshold Logic
Let recent motion scores be S. When history >= min_history:
low = mean(S) + k_low * std(S)  
high = mean(S) + k_high * std(S)  
EMA smoothing (smooth_factor > 0) stabilizes threshold drift.

## Stage Flow
1. Compute Stage 1 motion. If motion <= low: discard.
2. If motion >= high and spacing satisfied: accept (color) keyframe.
3. Else run Stage 2 on LBP-transformed frame; if motion2 >= high: accept (texture) keyframe.

## Output
Images: `kf_<milliseconds>_<color|texture>.jpg` inside per‑video folder `<output_dir>/<video_id>/`.
Optional masks: `mask_<milliseconds>_<label>.png` in `<mask_output_dir>/<video_id>/` when enabled.

## Usage
```python
from preprocessing.keyframes import extract_keyframes
frames = extract_keyframes("/path/to/video.mp4")  # uses default config dir
```

## Notes
- LBP placeholder currently returns original grayscale; plug in real LBP for richer texture filtering.
- All parameters are YAML-driven by design to enforce config-only policy.

## Next Step
Feed resulting keyframes to the embedding generator in `preprocessing/embeddings`.
