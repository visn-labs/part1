"""Stage 2 texture confirmation (LBP + MOG2)."""
from __future__ import annotations
import cv2
from typing import Dict, Tuple
from .lbp import compute_lbp
from .morph import apply_morph

class Stage2Texture:
    def __init__(self, cfg: Dict):
        mog_cfg = cfg.get('mog_texture', {})
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=mog_cfg.get('history', 500),
            varThreshold=mog_cfg.get('varThreshold', 16.0),
            detectShadows=mog_cfg.get('detectShadows', True)
        )
        lbp_cfg = cfg.get('lbp', {})
        self.radius = lbp_cfg.get('radius', 1)
        self.points = lbp_cfg.get('points', 8)
        self.apply_morphology = cfg.get('apply_morphology', True)
        self.morph_kernel_size = cfg.get('morph_kernel_size', 3)

    def process(self, frame_gray) -> Tuple[int, object, object]:
        lbp_img = compute_lbp(frame_gray, self.radius, self.points)
        mask = self.subtractor.apply(lbp_img)
        if self.apply_morphology:
            mask = apply_morph(mask, self.morph_kernel_size)
        motion = int(cv2.countNonZero(mask))
        return motion, mask, lbp_img

__all__ = ["Stage2Texture"]
