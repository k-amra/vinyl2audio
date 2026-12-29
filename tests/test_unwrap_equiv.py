from __future__ import annotations

import cv2
import numpy as np

from vinyl2audio.imaging.unwrap import polar_unwrap_raw90


def _reference_unwrap_maps(
    h: int,
    w: int,
    cx: float,
    cy: float,
    r_min: float,
    r_max: float,
    r_ref: float,
    scale: float,
    g1: float,
    g2: float,
) -> tuple[np.ndarray, np.ndarray]:
    th_mid = np.arctan2(h * 0.5 - cy, r_ref)
    th_half = np.arctan2(h * 0.52, r_ref)
    th0, th1 = th_mid - th_half, th_mid + th_half
    dth = 1.0 / (r_ref * scale)
    dr = 1.0 / scale
    n_s = int(np.ceil((th1 - th0) / dth))
    n_r = int(np.ceil((r_max - r_min) / dr))
    rs = r_min + np.arange(n_r, dtype=np.float64) * dr
    ts = th0 + np.arange(n_s, dtype=np.float64) * dth
    rr, tt = np.meshgrid(rs, ts)
    u = cx + rr * np.cos(tt)
    v = cy + rr * np.sin(tt)
    if g1 != 0.0 or g2 != 0.0:
        u0, v0 = w * 0.5, h * 0.5
        r_norm = np.hypot(u0, v0)
        du = (u - u0) / r_norm
        dv = (v - v0) / r_norm
        denom_inv = 1.0 - g1 * du - g2 * dv
        u = u0 + (du / denom_inv) * r_norm
        v = v0 + (dv / denom_inv) * r_norm
    return u.astype(np.float32), v.astype(np.float32)


def test_polar_unwrap_separable_trig_matches_reference() -> None:
    rng = np.random.default_rng(42)
    img_raw = rng.uniform(0.0, 1.0, size=(240, 320)).astype(np.float32)
    rot = np.rot90(img_raw, k=1)
    h, w = rot.shape
    cx, cy, r_min, r_max, r_ref, scale = -1500.0, 120.0, 1520.0, 1740.0, 1630.0, 0.5
    for g1, g2 in ((0.0, 0.0), (0.015, -0.008)):
        mx, my = _reference_unwrap_maps(h, w, cx, cy, r_min, r_max, r_ref, scale, g1, g2)
        expected = cv2.remap(rot, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        got, _ = polar_unwrap_raw90(img_raw, cx, cy, r_min, r_max, r_ref, scale=scale, g1=g1, g2=g2)
        assert np.max(np.abs(got - expected)) < 1e-5
