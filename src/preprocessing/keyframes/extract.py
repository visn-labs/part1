from __future__ import annotations
import os
from typing import List, Dict, Any
import yaml
from .hybrid_pipeline import HybridPipeline, load_hybrid_settings

def load_kf_config(config_dir: str) -> Dict[str, Any]:
    return load_hybrid_settings(config_dir)

def extract_keyframes(video_path: str, config_dir: str | None = None) -> List[Dict[str, Any]]:
    config_dir = config_dir or os.path.join(os.path.dirname(__file__), 'config')
    cfg = load_kf_config(config_dir)
    cfg['video_path'] = video_path  # inject target (YAML remains source of all other truth)
    pipeline = HybridPipeline(cfg)
    return pipeline.run()

__all__ = ["extract_keyframes", "load_kf_config"]
