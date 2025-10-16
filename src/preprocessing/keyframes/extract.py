from __future__ import annotations
import os
from typing import List, Dict, Any, Optional, Tuple
import yaml
from .hybrid_pipeline import HybridPipeline, load_hybrid_settings

def load_kf_config(config_dir: str) -> Dict[str, Any]:
    return load_hybrid_settings(config_dir)


_PIPELINE_CONTEXT: Dict[str, Dict[str, Any]] = {}


def _store_context(video_path: str, pipeline: HybridPipeline) -> None:
    context = {
        'frame_metrics': list(pipeline.frame_metrics),
        'score_summary': pipeline.score_summary,
    }
    norm = os.path.abspath(video_path)
    _PIPELINE_CONTEXT[video_path] = context
    _PIPELINE_CONTEXT[norm] = context


def get_pipeline_context(video_path: str) -> Optional[Dict[str, Any]]:
    return _PIPELINE_CONTEXT.get(video_path) or _PIPELINE_CONTEXT.get(os.path.abspath(video_path))


def _run_pipeline(video_path: str, config_dir: str | None = None) -> Tuple[List[Dict[str, Any]], HybridPipeline]:
    config_dir = config_dir or os.path.join(os.path.dirname(__file__), 'config')
    cfg = load_kf_config(config_dir)
    cfg['video_path'] = video_path
    pipeline = HybridPipeline(cfg)
    keyframes = pipeline.run()
    _store_context(video_path, pipeline)
    return keyframes, pipeline

def extract_keyframes(video_path: str, config_dir: str | None = None) -> List[Dict[str, Any]]:
    keyframes, _ = _run_pipeline(video_path, config_dir=config_dir)
    return keyframes

def extract_keyframes_with_metrics(video_path: str, config_dir: str | None = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    keyframes, pipeline = _run_pipeline(video_path, config_dir=config_dir)
    return keyframes, list(pipeline.frame_metrics), pipeline.score_summary


__all__ = [
    "extract_keyframes",
    "extract_keyframes_with_metrics",
    "load_kf_config",
    "get_pipeline_context",
]
