"""Registration feature maps."""
from __future__ import annotations

import cv2
import numpy as np


def make_polar_y_feature(u: np.ndarray, mask: np.ndarray, blur_y: int = 25) -> np.ndarray:
    """
    Remove straight vertical groove DC so registration locks strictly onto
    groove modulation wiggles, scratches, and dust (never repeating groove stripes).
    """
    by = blur_y | 1
    feat = u - cv2.GaussianBlur(u, (1, by), 0, by * 0.25)
    valid = mask > 127
    if np.any(valid):
        vals = feat[valid]
        med = float(np.median(vals))
        std = float(np.std(vals)) + 1e-6
        feat = np.clip((feat - med) / std, -4.0, 4.0)
    feat[~valid] = 0.0
    return np.ascontiguousarray(feat, dtype=np.float32)
