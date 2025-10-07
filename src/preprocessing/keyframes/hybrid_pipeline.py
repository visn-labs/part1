"""Hybrid keyframe extraction pipeline (v1) replicating v0 behavior with YAML-only configuration.

Features:
- Two-stage motion + texture confirmation.
- Adaptive online thresholds (mean + k*std with optional EMA smoothing).
- Per-video output subdirectories; optional mask saving.
- Minimum temporal spacing and max keyframe cap.
- Progress bar optional (tqdm) but omitted if not installed.
"""
from __future__ import annotations
import os, pathlib, time
from typing import Dict, Any, List
import cv2

from .adaptive_threshold import AdaptiveThresholdManager
from .stages.stage1 import Stage1Motion
from .stages.stage2 import Stage2Texture

from typing import Iterable, TypeVar, Any as _Any
T_iter = TypeVar('T_iter')
try:  # Attempt to import real tqdm
    from tqdm import tqdm as _real_tqdm  # type: ignore
    def _tqdm_wrapper(it: Iterable[T_iter], **kwargs: _Any) -> Iterable[T_iter]:
        return _real_tqdm(it, **kwargs)
    tqdm = _tqdm_wrapper  # type: ignore
except Exception:  # fallback noop
    def _tqdm_noop(it: Iterable[T_iter], **kwargs: _Any) -> Iterable[T_iter]:  # type: ignore
        return it
    tqdm = _tqdm_noop  # type: ignore

import yaml

def load_hybrid_settings(config_dir: str) -> Dict[str, Any]:
    files = [
        os.path.join(config_dir, 'base.yml'),
        os.path.join(config_dir, 'stage1.yml'),
        os.path.join(config_dir, 'stage2.yml'),
        os.path.join(config_dir, 'debug.yml'),
        os.path.join(config_dir, 'adaptive.yml'),
    ]
    merged: Dict[str, Any] = {}
    for f in files:
        if os.path.isfile(f):
            with open(f, 'r', encoding='utf-8') as fh:
                data = yaml.safe_load(fh) or {}
                merged.update(data)
    return merged


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def save_keyframe(frame, cfg: Dict[str, Any], timestamp: float, label: str, mask=None) -> str | None:
    out_dir = cfg['output_dir']
    ensure_dir(out_dir)
    ms = int(timestamp * 1000)
    fname = f"kf_{ms}_{label}.jpg"
    path = os.path.join(out_dir, fname)
    ok = cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, cfg.get('jpeg_quality', 90)])
    if ok and cfg.get('save_debug_masks') and mask is not None:
        mask_name = f"mask_{ms}_{label}.png"
        cv2.imwrite(os.path.join(cfg['mask_output_dir'], mask_name), mask)
    return path if ok else None


class HybridPipeline:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.stage1 = Stage1Motion(cfg)
        self.stage2 = Stage2Texture(cfg)
        # Adaptive threshold setup (flat keys or nested adaptive_threshold dict)
        adapt = cfg.get('adaptive_threshold') or {}
        def _g(name, default):
            return cfg.get(f'adaptive_{name}', adapt.get(name, default))
        self.adaptive_enabled = _g('enabled', True)
        self.adaptive = AdaptiveThresholdManager(
            window_size=_g('window_size', 300),
            k_low=_g('k_low', 1.0),
            k_high=_g('k_high', 3.0),
            min_history=_g('min_history', 30),
            default_low=cfg.get('low_motion_threshold', 5000),
            default_high=cfg.get('high_motion_threshold', 10000),
            smooth_factor=_g('smooth_factor', 0.0)
        )

    def run(self) -> List[Dict[str, Any]]:
        cfg = self.cfg
        video_path = cfg['video_path']
        if not os.path.isfile(video_path):
            raise FileNotFoundError(video_path)
        base_out = cfg.get('output_dir')
        if not base_out:
            raise ValueError('output_dir not defined in config')
        vid = pathlib.Path(video_path).stem.replace(' ', '_')
        per_video_out = os.path.join(base_out, vid)
        ensure_dir(per_video_out)
        if cfg.get('save_debug_masks'):
            mask_base = cfg.get('mask_output_dir', 'hybrid_keyframes/masks')
            per_video_mask = os.path.join(mask_base, vid)
            ensure_dir(per_video_mask)
            cfg['mask_output_dir'] = per_video_mask
        cfg['output_dir'] = per_video_out

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f'Could not open video: {video_path}')
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        min_dist_frames = max(1, int(cfg.get('min_distance_seconds', 1.0) * fps))

        last_saved_frame = -min_dist_frames
        frame_index = 0
        results: List[Dict[str, Any]] = []
        saved_count = 0
        iterator = range(total) if total > 0 else iter(int, 1)
        progress = tqdm(iterator, total=total, disable=not cfg.get('progress_bar', True), desc='Hybrid Pipeline')
        start = time.time()

        for _ in progress:
            ret, frame = cap.read()
            if not ret:
                break
            frame_index += 1
            fs = cfg.get('frame_step', 1)
            if fs > 1 and (frame_index % fs) != 0:
                continue
            scale = cfg.get('resize_scale', 1.0)
            if scale != 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if cfg.get('force_grayscale', True) else frame

            motion1, mask1 = self.stage1.process(frame_gray)
            if self.adaptive_enabled:
                low_thr, high_thr = self.adaptive.update(motion1)
            else:
                low_thr = cfg.get('low_motion_threshold', 5000)
                high_thr = cfg.get('high_motion_threshold', 10000)
            if motion1 <= low_thr:
                continue
            timestamp = frame_index / fps
            if motion1 >= high_thr:
                if frame_index - last_saved_frame >= min_dist_frames:
                    p = save_keyframe(frame, cfg, timestamp, 'color', mask1 if cfg.get('save_debug_masks') else None)
                    if p:
                        results.append({'timestamp': timestamp, 'file': p})
                        last_saved_frame = frame_index
                        saved_count += 1
                        if cfg.get('max_keyframes') and saved_count >= cfg['max_keyframes']:
                            break
                continue
            motion2, mask2, _ = self.stage2.process(frame_gray)
            if motion2 >= high_thr and frame_index - last_saved_frame >= min_dist_frames:
                p = save_keyframe(frame, cfg, timestamp, 'texture', mask2 if cfg.get('save_debug_masks') else None)
                if p:
                    results.append({'timestamp': timestamp, 'file': p})
                    last_saved_frame = frame_index
                    saved_count += 1
                    if cfg.get('max_keyframes') and saved_count >= cfg['max_keyframes']:
                        break

        cap.release()
        elapsed = time.time() - start
        if cfg.get('verbose', True):
            print(f"Hybrid pipeline finished for {vid}: {len(results)} keyframes in {elapsed:.2f}s")
        return results

__all__ = ["HybridPipeline", "load_hybrid_settings"]
