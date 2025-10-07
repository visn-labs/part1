"""Morphological open+close sequence to clean motion masks."""
from __future__ import annotations
import cv2
import numpy as np

_KERNEL_CACHE: dict[int, np.ndarray] = {}

def _get_kernel(ksize: int) -> np.ndarray:
    k = _KERNEL_CACHE.get(ksize)
    if k is None:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        _KERNEL_CACHE[ksize] = k
    return k

def apply_morph(mask, ksize: int = 3):
    if ksize <= 1:
        return mask
    k = _get_kernel(ksize)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k)
    return closed

__all__ = ["apply_morph"]
