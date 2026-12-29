"""Experimental readout estimators (not shipping).

Moved out of the vinyl2audio package in Phase 3 Commit 7: the shipping
readout is ``blend_shape`` (see vinyl2audio.tracking.run._shape_readout).
Kept here for research comparisons against the shipped decoder.
"""
from __future__ import annotations

import cv2
import numpy as np


def est_half_height(rot: np.ndarray, loc: np.ndarray, frac: float = 0.30, max_shift: float = 3.0) -> np.ndarray:
    """
    Vectorized falling-edge crossing at I_land + frac*(I_peak - I_land), anchored on `loc`.
    Dodges inner glare and peak-height jitter; falls back to `loc` if no clean crossing exists.
    """
    sm = cv2.GaussianBlur(np.maximum(rot, 0.0).astype(np.float32), (0, 0), sigmaX=0.8, sigmaY=0.35)
    k, h = loc.shape
    w = sm.shape[1]
    out = loc.copy()
    p_offs = np.arange(-5, 2, dtype=np.int32)
    l_offs = np.arange(1, 6, dtype=np.int32)
    d_offs = np.arange(0, 11, dtype=np.int32)
    for i in range(k):
        g = loc[i]
        ok = np.isfinite(g) & (g >= 8.0) & (g <= w - 9.0)
        ys = np.flatnonzero(ok)
        if ys.size == 0:
            continue
        xc = np.round(g[ys]).astype(np.int32)
        p_vals = sm[ys[:, None], xc[:, None] + p_offs[None, :]]
        ip = xc - 5 + np.argmax(p_vals, axis=1)
        vp = np.max(p_vals, axis=1)
        vl = np.min(sm[ys[:, None], xc[:, None] + l_offs[None, :]], axis=1)
        tgt = vl + float(frac) * (vp - vl)
        j = ip[:, None] + d_offs[None, :]
        jc = np.clip(j, 0, w - 2)
        v0 = sm[ys[:, None], jc]
        v1 = sm[ys[:, None], jc + 1]
        in_rng = (j <= xc[:, None] + 5) & (j >= ip[:, None]) & (j < w - 1)
        cross = in_rng & (v0 >= tgt[:, None]) & (v1 < tgt[:, None]) & ((v0 - v1) > 1e-6)
        has = cross.any(axis=1)
        ci = np.argmax(cross, axis=1)
        ar = np.arange(ys.size)
        j0 = jc[ar, ci].astype(np.float64)
        v0f = v0[ar, ci].astype(np.float64)
        v1f = v1[ar, ci].astype(np.float64)
        xcross = j0 + (v0f - tgt.astype(np.float64)) / np.maximum(v0f - v1f, 1e-9)
        keep = has & ((vp - vl) >= 0.05) & (np.abs(xcross - g[ys]) <= float(max_shift))
        out[i, ys[keep]] = xcross[keep]
    return out


def est_template_grad(
    rot: np.ndarray, loc: np.ndarray, hw: int = 6, max_shift: float = 2.5
) -> np.ndarray:
    """
    Vectorized gradient-space empirical template MLE anchored strictly on `loc`.
    Builds a per-groove median gradient profile from THIS frame only (zero leakage),
    then refines each row via coarse-to-fine NCC + parabolic peak interpolation.
    """
    blurred = cv2.GaussianBlur(np.sqrt(np.maximum(rot, 0.0)).astype(np.float32), (0, 0), sigmaX=0.8, sigmaY=0.35)
    src = -cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    k, h = loc.shape
    w = src.shape[1]
    out = loc.copy()
    pad = 3
    x_offs = np.arange(-hw, hw + 1, dtype=np.float64)
    x_offs_i = x_offs.astype(np.int32)
    u_fine = np.linspace(-hw - pad, hw + pad, (2 * (hw + pad)) * 4 + 1)
    coarse_d = np.arange(-2.0, 2.01, 0.25)
    fine_off = np.arange(-0.25, 0.26, 0.05)
    for i in range(k):
        g = loc[i]
        ok = np.isfinite(g) & (g > hw + pad + 2) & (g < w - hw - pad - 3)
        ys = np.flatnonzero(ok)
        if ys.size < 80:
            continue
        ys_t = ys[:: max(1, ys.size // 600)]
        x_q = g[ys_t, None] + u_fine[None, :]
        x0_q = np.floor(x_q).astype(np.int32)
        fr = (x_q - x0_q).astype(np.float32)
        vals = (1.0 - fr) * src[ys_t[:, None], x0_q] + fr * src[ys_t[:, None], x0_q + 1]
        prof = np.median(vals, axis=0).astype(np.float64)

        T = np.stack([np.interp(x_offs - d, u_fine, prof) for d in coarse_d], axis=1)
        T -= T.mean(axis=0, keepdims=True)
        T /= np.linalg.norm(T, axis=0, keepdims=True) + 1e-12

        gi = np.round(g[ys]).astype(np.int32)
        Y = src[ys[:, None], gi[:, None] + x_offs_i[None, :]].astype(np.float64)
        Y -= Y.mean(axis=1, keepdims=True)
        Y /= np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12

        d_best = coarse_d[np.argmax(Y @ T, axis=1)]
        d_grid = d_best[:, None] + fine_off[None, :]
        f_scores = np.empty_like(d_grid)
        n_rows, nw = Y.shape
        for fi in range(len(fine_off)):
            q = (x_offs[None, :] - d_grid[:, fi : fi + 1]).ravel()
            Tf = np.interp(q, u_fine, prof).reshape(n_rows, nw)
            Tf -= Tf.mean(axis=1, keepdims=True)
            Tf /= np.linalg.norm(Tf, axis=1, keepdims=True) + 1e-12
            f_scores[:, fi] = np.sum(Y * Tf, axis=1)

        bi = np.argmax(f_scores, axis=1)
        d_ref = d_grid[np.arange(n_rows), bi]
        im = np.flatnonzero((bi > 0) & (bi < len(fine_off) - 1))
        if im.size:
            jm = bi[im]
            yl, yc, yr = f_scores[im, jm - 1], f_scores[im, jm], f_scores[im, jm + 1]
            den = yl - 2.0 * yc + yr
            adj = np.where(den < -1e-12, 0.5 * (yl - yr) / np.where(den < -1e-12, den, -1.0), 0.0)
            d_ref[im] += np.clip(adj, -0.5, 0.5) * 0.05
        x_new = gi + d_ref
        keep = np.abs(x_new - g[ys]) <= float(max_shift)
        out[i, ys[keep]] = x_new[keep]
    return out
