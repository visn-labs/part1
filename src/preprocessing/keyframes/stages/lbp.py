"""Local Binary Pattern (uniform) implementation similar to v0 expectations."""
from __future__ import annotations
import numpy as np
import cv2

def compute_lbp(gray, radius: int = 1, points: int = 8):
    """Vectorized circular LBP computation.

    Optimizations:
    - Single allocation for result.
    - Precompute integer (dy, dx) offsets.
    - Avoid per-iteration zero alloc by slicing padded array.
    - Bit accumulation without temporary casting churn.
    """
    if gray.ndim == 3:
        gray_img = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    else:
        gray_img = gray
    gray_img = np.ascontiguousarray(gray_img, dtype=np.uint8)
    h, w = gray_img.shape
    lbp = np.zeros((h, w), dtype=np.uint8)
    angles = np.linspace(0, 2 * np.pi, points, endpoint=False)
    offsets = [(int(round(radius * np.sin(a))), int(round(radius * np.cos(a)))) for a in angles]
    # Pad once so we can slice without bounds checks each loop
    pad = radius
    padded = np.pad(gray_img, pad, mode='edge')
    center = padded[pad:pad + h, pad:pad + w]
    for idx, (dy, dx) in enumerate(offsets):
        sy = pad + dy
        sx = pad + dx
        neigh = padded[sy:sy + h, sx:sx + w]
        lbp |= ((neigh >= center).astype(np.uint8) << idx)
    return lbp

__all__ = ["compute_lbp"]
