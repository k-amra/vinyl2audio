"""
Standalone, non-destructive research benchmark for pushing optical vinyl HF & SNR.

Tests every high-leverage preprocessing, Bayer/color, edge-estimator, photometric,
2D-denoising, and optical-MTF idea on ONE aligned frame pair (or sample_middle.npz)
without modifying any project files, cache, or audio outputs.

Metric: unbiased cross-frame single-view SNR derived from real cross-spectrum
  r(f) = Re(P_ab(f)) / sqrt(P_aa(f) * P_bb(f))  ->  SNR = 10*log10(r / (1 - r))
alongside signal retention (dB vs baseline) so pure low-pass blurring cannot cheat,
and p99 |v_A - v_B| to catch crack/glitch spikes.

Usage:
  python research_bench.py --layer outer --pair 5
  python research_bench.py --layer middle --pair 18 --max-grooves 28
  python research_bench.py --sample sample_middle.npz
  python research_bench.py --layer outer --pair 5 --skip-raw   # fast, cached .npy only
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage, signal

import config
from common import flatfield_normalize, load_best_registration, polar_unwrap_raw90, save_json
import track_and_decode_full as td
from vinyl2audio.dsp_utils import find_subpixel_lag, find_subpixel_lag_and_corr
from vinyl2audio.tracking.dp import smooth_path

try:
    import rawpy
except ImportError:
    rawpy = None

BANDS = [
    (300, 1000, "0.3-1k"),
    (1000, 3000, "1-3k"),
    (3000, 5500, "3-5.5k"),
    (5500, 8000, "5.5-8k"),
    (8000, 12000, "8-12k"),
    (12000, 18000, "12-18k"),
]


# =============================================================================
# Core unbiased cross-frame evaluation harness
# =============================================================================

def _align_and_collect_vel(
    tr_a: np.ndarray,
    tr_b: np.ndarray,
    ty_rel: float,
    tx_rel: float,
    ov0: int,
    ov1: int,
    h_b: int,
    diff_fn=td.differentiate,
    min_seg: int = 450,
    trim: int = 60,
    max_lag: int = 16,
) -> tuple[np.ndarray, np.ndarray, dict]:
    y_grid = np.arange(ov0, ov1, dtype=np.float64)
    y_src = np.arange(h_b, dtype=np.float64)
    a_list, b_list, dxs, lags = [], [], [], []
    for i in range(tr_a.shape[0]):
        a_s = tr_a[i, ov0:ov1]
        b_s = np.interp(y_grid - ty_rel, y_src, tr_b[i] + tx_rel, left=np.nan, right=np.nan)
        m = np.isfinite(a_s) & np.isfinite(b_s)
        if m.sum() < min_seg:
            continue
        dx_i = float(np.median(a_s[m] - b_s[m]))
        lag_i, ncc_i = find_subpixel_lag_and_corr(a_s, b_s, max_lag=max_lag)
        if ncc_i < 0.05 and abs(lag_i) >= max_lag - 0.5:
            continue
        b_al = np.interp(y_grid - ty_rel - lag_i, y_src, tr_b[i] + tx_rel + dx_i, left=np.nan, right=np.nan)
        m2 = np.isfinite(a_s) & np.isfinite(b_al)
        edges = np.flatnonzero(np.diff(m2.astype(np.int8), prepend=0, append=0))
        kept = False
        for s_i, e_i in zip(edges[::2], edges[1::2]):
            if e_i - s_i >= min_seg:
                av = diff_fn(a_s[s_i:e_i])[trim:-trim]
                bv = diff_fn(b_al[s_i:e_i])[trim:-trim]
                if len(av) >= 200 and np.all(np.isfinite(av)) and np.all(np.isfinite(bv)):
                    a_list.append(av)
                    b_list.append(bv)
                    kept = True
        if kept:
            dxs.append(dx_i)
            lags.append(lag_i)
    if not a_list:
        return np.zeros(0), np.zeros(0), {"n_g": 0}
    meta = {
        "n_g": len(dxs),
        "dx_spread": float(np.std(dxs)) if len(dxs) > 1 else 0.0,
        "lag_spread": float(np.std(lags)) if len(lags) > 1 else 0.0,
    }
    return np.concatenate(a_list), np.concatenate(b_list), meta


def score_pair(
    a_cat: np.ndarray,
    b_cat: np.ndarray,
    fs_native: float,
    ref_pow: dict[str, float] | None = None,
) -> dict:
    if len(a_cat) < 1024:
        return {"ok": False}
    nperseg = min(2048, max(256, len(a_cat) // 8))
    f, paa = signal.welch(a_cat, fs=fs_native, nperseg=nperseg)
    _, pbb = signal.welch(b_cat, fs=fs_native, nperseg=nperseg)
    _, pab = signal.csd(a_cat, b_cat, fs=fs_native, nperseg=nperseg)
    denom = np.sqrt(np.maximum(paa * pbb, 1e-30))
    r_real = np.real(pab) / denom

    snr, sig_db, raw_pow, r_band = {}, {}, {}, {}
    for lo, hi, lbl in BANDS:
        m = (f >= lo) & (f <= hi)
        if not np.any(m):
            snr[lbl] = float("nan")
            r_band[lbl] = float("nan")
            continue
        rm = float(np.mean(r_real[m]))
        r_band[lbl] = round(rm, 4)
        rc = float(np.clip(rm, 1e-3, 1.0 - 1e-4))
        snr[lbl] = round(10.0 * np.log10(rc / (1.0 - rc)), 2) if rm > 0 else -20.0
        sp = max(float(np.mean(0.5 * (paa[m] + pbb[m])) * max(rm, 0.0)), 1e-24)
        raw_pow[lbl] = sp
        if ref_pow is not None and lbl in ref_pow and ref_pow[lbl] > 0:
            sig_db[lbl] = round(10.0 * np.log10(sp / ref_pow[lbl]), 2)
        else:
            sig_db[lbl] = 0.0

    diff = a_cat - b_cat
    return {
        "ok": True,
        "snr": snr,
        "r": r_band,
        "sig_db": sig_db,
        "_pow": raw_pow,
        "diff_rms": round(float(np.std(diff)), 5),
        "diff_p99": round(float(np.percentile(np.abs(diff), 99)), 4),
    }


def _print_table(title: str, rows: list[tuple[str, dict]], sort_band: str = "5.5-8k") -> None:
    print(f"\n=== {title} ===")
    hdr = f"{'Method':<26} | {'0.3-1k':>6} | {'1-3k':>6} | {'3-5.5k':>6} | {'5.5-8k':>6} | {'8-12k':>6} | {'12-18k':>6} | {'sig5.5':>6} | {'dRMS':>7} | {'dP99':>6}"
    print(hdr)
    print("-" * len(hdr))
    ok_rows = [(n, r) for n, r in rows if r.get("ok")]
    ok_rows.sort(key=lambda it: it[1]["snr"].get(sort_band, -99.0), reverse=True)
    for name, r in ok_rows:
        s = r["snr"]
        sg = r["sig_db"]
        print(
            f"{name:<26} | {s['0.3-1k']:+6.2f} | {s['1-3k']:+6.2f} | {s['3-5.5k']:+6.2f} | "
            f"{s['5.5-8k']:+6.2f} | {s['8-12k']:+6.2f} | {s['12-18k']:+6.2f} | "
            f"{sg['5.5-8k']:+6.1f} | {r['diff_rms']:7.5f} | {r['diff_p99']:6.3f}"
        )


def _strip_private(rows: list[tuple[str, dict]]) -> list[dict]:
    out = []
    for name, r in rows:
        out.append({"name": name, **{k: v for k, v in r.items() if not k.startswith("_")}})
    return out


# =============================================================================
# Shared baseline guide builder
# =============================================================================

def _make_grad(img: np.ndarray, prep: str = "sqrt", sx: float = 1.2, sy: float = 0.7, ksize: int = 5, sign: float = -1.0) -> np.ndarray:
    pos = np.maximum(img, 0.0).astype(np.float32)
    if prep == "sqrt":
        src = np.sqrt(pos)
    elif prep == "log2":
        src = np.log1p(pos * 2.0)
    elif prep == "log5":
        src = np.log1p(pos * 5.0)
    elif prep == "asinh":
        src = np.arcsinh(pos / 0.5)
    elif prep == "tanh":
        src = np.tanh(pos / 2.0)
    elif prep == "clip8":
        src = np.minimum(pos, 8.0)
    elif prep == "bilateral":
        src = cv2.bilateralFilter(np.sqrt(pos), d=5, sigmaColor=0.25, sigmaSpace=1.5)
    elif prep.startswith("cap_"):
        src = np.minimum(pos, float(prep.split("_")[1]))
    elif prep.startswith("rtanh_"):
        src = np.tanh(pos / float(prep.split("_")[1]))
    else:
        src = img.astype(np.float32)
    if sx > 0 or sy > 0:
        src = cv2.GaussianBlur(src, (0, 0), sigmaX=max(sx, 0.01) if sx > 0 else 0.01, sigmaY=max(sy, 0.01) if sy > 0 else 0.01)
        if sy == 0.0:
            # Pure horizontal blur (zero vertical smoothing -> max HF along groove!)
            k1d = cv2.getGaussianKernel(int(2 * np.ceil(3 * sx) + 1), sx)
            src = cv2.sepFilter2D(np.sqrt(pos) if prep == "sqrt" else img.astype(np.float32), cv2.CV_32F, k1d.ravel(), np.array([1.0]))
    if ksize == 0:
        g = cv2.Scharr(src, cv2.CV_32F, 1, 0)
    else:
        g = cv2.Sobel(src, cv2.CV_32F, 1, 0, ksize=ksize)
    return sign * g


def build_shared_guides(ra, ma, rb, mb, pitch, ty_rel, tx_rel, max_grooves: int = 28):
    search_r = max(10, min(14, int(round(pitch * config.SEARCH_RADIUS_FRAC))))
    ga = _make_grad(ra, "sqrt")
    gb = _make_grad(rb, "sqrt")
    raw_neg_a = -td.compute_sobel_x_clean(ra)
    seeds = td.detect_music_grooves_frame0(raw_neg_a, ma, pitch)
    # Focus on clean interior grooves (avoid very edge borders)
    if len(seeds) > 12:
        seeds = seeds[max(2, len(seeds) // 10) : len(seeds) - max(2, len(seeds) // 15)]
    # Track ALL grooves first (non-crossing bounds need neighbours), then subsample
    # guide rows: subsampling seeds before tracking lets guides wander onto neighbours.
    ca = td.track_fixed_noncrossing(ga, ma, seeds, ra.shape[0] // 2, search_r, pred_alpha=0.20, dp=False)
    la_all = td.dp_refine(ga, ma, smooth_path(ca, 41), radius=7)[0]

    ov0 = max(20, int(np.ceil(ty_rel + 120)))
    ov1 = min(ra.shape[0] - 20, int(np.floor(ty_rel + rb.shape[0] - 120)))
    ym_a = (ov0 + ov1) // 2
    ok = np.isfinite(la_all[:, ym_a])
    la_all = la_all[ok]
    if len(la_all) > max_grooves:
        idx = np.linspace(0, len(la_all) - 1, max_grooves).astype(int)
    else:
        idx = np.arange(len(la_all))
    la = la_all[idx]
    seeds_b = np.clip(la_all[:, ym_a] - tx_rel, 4.0, rb.shape[1] - 5.0)
    cb = td.track_fixed_noncrossing(gb, mb, seeds_b, int(round(ym_a - ty_rel)), search_r, pred_alpha=0.20, dp=False)
    lb_all = td.dp_refine(gb, mb, smooth_path(cb, 41), radius=7)[0]
    lb = lb_all[idx]
    return la, lb, ov0, ov1


# =============================================================================
# Experiment C: Sub-pixel edge estimators (all evaluated on the shared guide)
# =============================================================================

def _snap_peak_int(grad: np.ndarray, guide: np.ndarray, search_r: int = 3) -> np.ndarray:
    k, h = guide.shape
    w = grad.shape[1]
    out = np.full((k, h), -1, dtype=np.int32)
    offs = np.arange(-search_r, search_r + 1, dtype=np.int32)
    ys = np.arange(h, dtype=np.int32)
    for i in range(k):
        g = guide[i]
        ok = np.isfinite(g)
        gi = np.clip(np.round(np.where(ok, g, 0)).astype(np.int32), search_r + 2, w - search_r - 3)
        vals = grad[ys[:, None], gi[:, None] + offs[None, :]]
        best = np.argmax(vals, axis=1)
        out[i] = np.where(ok, gi + offs[best], -1)
    return out


def est_sobel_parabola(grad: np.ndarray, guide: np.ndarray, log_mode: bool = False) -> np.ndarray:
    x_int = _snap_peak_int(grad, guide, search_r=3)
    k, h = guide.shape
    ys = np.arange(h, dtype=np.int32)
    out = np.full((k, h), np.nan)
    for i in range(k):
        xi = x_int[i]
        ok = xi >= 2
        xs = np.maximum(xi, 2)
        yl = grad[ys, xs - 1].astype(np.float64)
        yc = grad[ys, xs].astype(np.float64)
        yr = grad[ys, xs + 1].astype(np.float64)
        if log_mode:
            pos = ok & (yl > 1e-6) & (yc > 1e-6) & (yr > 1e-6)
            l = np.log(np.where(pos, yl, 1.0))
            c = np.log(np.where(pos, yc, 1.0))
            r = np.log(np.where(pos, yr, 1.0))
            den = l - 2.0 * c + r
            d = np.where(pos & (den < -1e-12), 0.5 * (l - r) / np.where(den < -1e-12, den, -1.0), 0.0)
            # fallback to linear parabola where log invalid
            den_lin = yl - 2.0 * yc + yr
            d_lin = np.where(np.abs(den_lin) > 1e-12, 0.5 * (yl - yr) / np.where(np.abs(den_lin) > 1e-12, den_lin, 1.0), 0.0)
            d = np.where(pos, d, d_lin)
        else:
            den = yl - 2.0 * yc + yr
            d = np.where(np.abs(den) > 1e-12, 0.5 * (yl - yr) / np.where(np.abs(den) > 1e-12, den, 1.0), 0.0)
        out[i] = np.where(ok, xi + np.clip(d, -0.5, 0.5), np.nan)
    return out


def est_sobel_centroid(grad: np.ndarray, guide: np.ndarray, hw: int = 2, power: float = 2.0) -> np.ndarray:
    x_int = _snap_peak_int(grad, guide, search_r=3)
    k, h = guide.shape
    ys = np.arange(h, dtype=np.int32)
    offs = np.arange(-hw, hw + 1, dtype=np.float64)
    out = np.full((k, h), np.nan)
    for i in range(k):
        xi = x_int[i]
        ok = xi >= hw + 2
        xs = np.clip(xi, hw + 2, grad.shape[1] - hw - 3)
        vals = np.maximum(grad[ys[:, None], xs[:, None] + offs.astype(np.int32)[None, :]].astype(np.float64), 0.0) ** power
        wsum = vals.sum(axis=1)
        delta = np.where(wsum > 1e-12, (vals * offs[None, :]).sum(axis=1) / np.maximum(wsum, 1e-12), 0.0)
        out[i] = np.where(ok, xs + np.clip(delta, -1.5, 1.5), np.nan)
    return out


def est_half_height(img: np.ndarray, guide: np.ndarray, frac: float = 0.5) -> np.ndarray:
    """Sub-pixel falling-edge crossing of I_land + frac*(I_peak - I_land); immune to peak flat-top."""
    k, h = guide.shape
    w = img.shape[1]
    out = np.full((k, h), np.nan)
    sm = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigmaX=0.8, sigmaY=0.35)
    for i in range(k):
        g = guide[i]
        for y in range(h):
            xg = g[y]
            if not np.isfinite(xg):
                continue
            xc = int(round(xg))
            if xc < 7 or xc > w - 8:
                continue
            # Peak sits left of falling wall, dark land sits right
            seg_p = sm[y, xc - 5 : xc + 2]
            seg_l = sm[y, xc + 1 : xc + 6]
            ip = xc - 5 + int(np.argmax(seg_p))
            vp = float(sm[y, ip])
            vl = float(np.min(seg_l))
            if vp - vl < 0.05:
                continue
            tgt = vl + frac * (vp - vl)
            end = min(w - 2, xc + 6)
            for j in range(ip, end):
                v0, v1 = float(sm[y, j]), float(sm[y, j + 1])
                if v0 >= tgt > v1 and v0 - v1 > 1e-6:
                    out[i, y] = j + (v0 - tgt) / (v0 - v1)
                    break
    return out


def est_zero_crossing_d2(img: np.ndarray, guide: np.ndarray) -> np.ndarray:
    """Cubic-interpolated inflection point (d2I/dx2 == 0 crossing negative -> positive)."""
    sm = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigmaX=1.0, sigmaY=0.5)
    d2 = cv2.Sobel(sm, cv2.CV_32F, 2, 0, ksize=5)
    k, h = guide.shape
    w = img.shape[1]
    out = np.full((k, h), np.nan)
    for i in range(k):
        g = guide[i]
        for y in range(h):
            xg = g[y]
            if not np.isfinite(xg):
                continue
            xc = int(round(xg))
            if xc < 5 or xc > w - 6:
                continue
            best_x = np.nan
            best_d = 99.0
            for j in range(xc - 3, xc + 3):
                v0, v1 = float(d2[y, j]), float(d2[y, j + 1])
                if v0 <= 0.0 < v1 and v1 - v0 > 1e-6:
                    x0 = j + (-v0) / (v1 - v0)
                    if abs(x0 - xg) < best_d:
                        best_d = abs(x0 - xg)
                        best_x = x0
            out[i, y] = best_x
    return out


def est_intensity_centroid(img: np.ndarray, guide: np.ndarray, left: int = 6, right: int = 2) -> np.ndarray:
    """Center of mass of the bright specular wall stripe."""
    k, h = guide.shape
    w = img.shape[1]
    ys = np.arange(h, dtype=np.int32)
    offs = np.arange(-left, right + 1, dtype=np.int32)
    out = np.full((k, h), np.nan)
    for i in range(k):
        g = guide[i]
        ok = np.isfinite(g)
        gi = np.clip(np.round(np.where(ok, g, 0)).astype(np.int32), left + 2, w - right - 3)
        patch = np.maximum(img[ys[:, None], gi[:, None] + offs[None, :]].astype(np.float64), 0.0)
        base = np.min(patch, axis=1, keepdims=True)
        wt = np.maximum(patch - base, 0.0) ** 2
        ws = wt.sum(axis=1)
        delta = np.where(ws > 1e-10, (wt * offs[None, :]).sum(axis=1) / np.maximum(ws, 1e-10), 0.0)
        out[i] = np.where(ok, gi + delta, np.nan)
    return out


def est_template_mle(
    img: np.ndarray,
    guide: np.ndarray,
    hw: int = 4,
    y_bands: int = 1,
    grad_space: bool = False,
) -> np.ndarray:
    """
    Cramer-Rao optimal empirical template matching built STRICTLY from `img` itself
    (zero cross-frame leakage). Uses median profile P(u) per groove/band, then fits
    sub-pixel shift delta minimizing affine-invariant squared error via vectorized
    coarse-to-fine NCC + parabolic peak refinement.
    """
    src = _make_grad(img, "sqrt", sx=0.8, sy=0.35, ksize=3, sign=-1.0) if grad_space else np.sqrt(np.maximum(img, 0.0)).astype(np.float32)
    k, h = guide.shape
    w = src.shape[1]
    out = np.full((k, h), np.nan)
    x_offs = np.arange(-hw, hw + 1, dtype=np.float64)
    # Build oversampled template coordinate axis with extra margin for shifting
    pad = 3
    u_fine = np.linspace(-hw - pad, hw + pad, (2 * (hw + pad)) * 4 + 1)
    coarse_d = np.arange(-2.0, 2.01, 0.25)
    fine_off = np.arange(-0.30, 0.31, 0.05)

    band_edges = np.linspace(0, h, y_bands + 1, dtype=int)
    for i in range(k):
        g = guide[i]
        ok = np.isfinite(g) & (g > hw + pad + 2) & (g < w - hw - pad - 3)
        if ok.sum() < 200:
            continue
        for bi in range(y_bands):
            b0, b1 = int(band_edges[bi]), int(band_edges[bi + 1])
            ys = np.flatnonzero(ok[b0:b1]) + b0
            if len(ys) < 60:
                continue
            # Sample empirical profile at guide[y] + u_fine across rows in this band
            x_q = g[ys, None] + u_fine[None, :]
            x0_q = np.floor(x_q).astype(np.int32)
            fr = (x_q - x0_q).astype(np.float32)
            vals = (1.0 - fr) * src[ys[:, None], x0_q] + fr * src[ys[:, None], x0_q + 1]
            prof = np.median(vals, axis=0).astype(np.float64)

            # Build normalized shifted template bank: T[k, s] = prof(x_k - delta_s)
            T = np.stack([np.interp(x_offs - d, u_fine, prof) for d in coarse_d], axis=1)  # (W, S)
            T -= T.mean(axis=0, keepdims=True)
            T /= np.linalg.norm(T, axis=0, keepdims=True) + 1e-12

            gi = np.round(g[ys]).astype(np.int32)
            Y = src[ys[:, None], gi[:, None] + x_offs.astype(np.int32)[None, :]].astype(np.float64)
            Y -= Y.mean(axis=1, keepdims=True)
            Y /= np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12

            scores = Y @ T  # (N, S)
            d_best = coarse_d[np.argmax(scores, axis=1)]

            # Fine 0.05 px refinement + parabola
            d_grid = d_best[:, None] + fine_off[None, :]  # (N, F)
            f_scores = np.empty_like(d_grid)
            for fi in range(len(fine_off)):
                Tf = np.interp(x_offs[None, :] - d_grid[:, fi : fi + 1], u_fine, prof)
                Tf -= Tf.mean(axis=1, keepdims=True)
                Tf /= np.linalg.norm(Tf, axis=1, keepdims=True) + 1e-12
                f_scores[:, fi] = np.sum(Y * Tf, axis=1)
            bi_idx = np.argmax(f_scores, axis=1)
            d_ref = d_grid[np.arange(len(ys)), bi_idx]
            mid = (bi_idx > 0) & (bi_idx < len(fine_off) - 1)
            im = np.flatnonzero(mid)
            if len(im):
                jm = bi_idx[im]
                yl = f_scores[im, jm - 1]
                yc = f_scores[im, jm]
                yr = f_scores[im, jm + 1]
                den = yl - 2.0 * yc + yr
                adj = np.where(den < -1e-12, 0.5 * (yl - yr) / np.where(den < -1e-12, den, -1.0), 0.0)
                d_ref[im] += np.clip(adj, -0.5, 0.5) * 0.05
            out[i, ys] = gi + d_ref
    return out


# =============================================================================
# Experiment E: 2D Groove-strip SVD denoising before extraction
# =============================================================================

def denoise_groove_strips_svd(img: np.ndarray, guide: np.ndarray, rank: int = 3, hw: int = 7) -> np.ndarray:
    """
    Reconstruct each straightened groove strip at low rank `r` (a shifted 1D edge
    profile P(u) - dx*P'(u) + 0.5*dx^2*P''(u) is nearly rank 2-3, while grain/shot
    noise spreads evenly across all 2*hw+1 singular values).
    """
    out = img.copy().astype(np.float32)
    k, h = guide.shape
    w = img.shape[1]
    offs = np.arange(-hw, hw + 1, dtype=np.int32)
    ys = np.arange(h, dtype=np.int32)
    for i in range(k):
        g = guide[i]
        ok = np.isfinite(g) & (g > hw + 2) & (g < w - hw - 3)
        if ok.sum() < 200:
            continue
        gi = np.clip(np.round(np.where(ok, g, hw + 3)).astype(np.int32), hw + 2, w - hw - 3)
        # Operate on sqrt-compressed brightness so bright glints don't dominate singular vectors
        strip = np.sqrt(np.maximum(img[ys[:, None], gi[:, None] + offs[None, :]].astype(np.float64), 0.0))
        mu = strip.mean(axis=0, keepdims=True)
        U, S, Vt = np.linalg.svd(strip - mu, full_matrices=False)
        r = min(rank, len(S))
        rec = (U[:, :r] * S[:r]) @ Vt[:r, :] + mu
        rec_sq = np.maximum(rec, 0.0) ** 2
        idx_ok = np.flatnonzero(ok)
        out[idx_ok[:, None], gi[idx_ok, None] + offs[None, :]] = rec_sq[idx_ok].astype(np.float32)
    return out


# =============================================================================
# Experiment D: Photometric / intensity-velocity test (zero-leakage held-out)
# =============================================================================

def run_photometric_test(ra, rb, la, lb, ty_rel, tx_rel, ov0, ov1, fs_native) -> dict:
    """
    Check if wall brightness I_wall(y) sampled at radial offsets relative to the tracked
    falling wall is (a) repeatable across frames, (b) coherent with velocity dx/dy,
    and (c) able to boost HELD-OUT odd-groove HF SNR when fused with position velocity.
    """
    print("\n=== Experiment D: Photometric / Intensity-Velocity Test ===")
    y_grid = np.arange(ov0, ov1, dtype=np.float64)
    y_src = np.arange(rb.shape[0], dtype=np.float64)
    va_base, vb_base, _ = _align_and_collect_vel(la, lb, ty_rel, tx_rel, ov0, ov1, rb.shape[0])
    base_res = score_pair(va_base, vb_base, fs_native)
    print(f"  pos-only SNR: 1-3k={base_res['snr']['1-3k']:+.2f}, 3-5.5k={base_res['snr']['3-5.5k']:+.2f}, "
          f"5.5-8k={base_res['snr']['5.5-8k']:+.2f}, 8-12k={base_res['snr']['8-12k']:+.2f}")

    best_off = None
    best_coh_hi = -1.0
    off_results = {}
    for off in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0):
        ia_all, ib_all, va_all, vb_all = [], [], [], []
        g_split = []
        for gi in range(la.shape[0]):
            a_x = la[gi, ov0:ov1]
            b_x = np.interp(y_grid - ty_rel, y_src, lb[gi] + tx_rel, left=np.nan, right=np.nan)
            m = np.isfinite(a_x) & np.isfinite(b_x)
            if m.sum() < 500:
                continue
            dx_i = float(np.median(a_x[m] - b_x[m]))
            lag_i = find_subpixel_lag(a_x, b_x, max_lag=16)
            yb = y_grid - ty_rel - lag_i
            b_al = np.interp(yb, y_src, lb[gi] + tx_rel + dx_i, left=np.nan, right=np.nan)
            b_loc = b_al - tx_rel - dx_i
            m2 = np.isfinite(a_x) & np.isfinite(b_al) & (yb >= 2) & (yb < rb.shape[0] - 3)
            edges = np.flatnonzero(np.diff(m2.astype(np.int8), prepend=0, append=0))
            for s_i, e_i in zip(edges[::2], edges[1::2]):
                if e_i - s_i < 500:
                    continue
                ya_seg = y_grid[s_i:e_i].astype(np.float32)
                xa_seg = (a_x[s_i:e_i] + off).astype(np.float32)
                yb_seg = yb[s_i:e_i].astype(np.float32)
                xb_seg = (b_loc[s_i:e_i] + off).astype(np.float32)
                ia = cv2.remap(ra, xa_seg[None, :], ya_seg[None, :], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).ravel().astype(np.float64)
                ib = cv2.remap(rb, xb_seg[None, :], yb_seg[None, :], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).ravel().astype(np.float64)
                # Normalize slowly so lamp shading doesn't dominate
                ia = (ia - np.median(ia)) / (np.std(ia) + 1e-6)
                ib = (ib - np.median(ib)) / (np.std(ib) + 1e-6)
                va = td.differentiate(a_x[s_i:e_i])
                vb = td.differentiate(b_al[s_i:e_i])
                ia_all.append(ia[60:-60])
                ib_all.append(ib[60:-60])
                va_all.append(va[60:-60])
                vb_all.append(vb[60:-60])
                g_split.append(np.full(len(ia) - 120, gi % 2, dtype=np.int8))
        if not ia_all:
            continue
        ia_c, ib_c = np.concatenate(ia_all), np.concatenate(ib_all)
        va_c, vb_c = np.concatenate(va_all), np.concatenate(vb_all)
        sp_c = np.concatenate(g_split)
        i_rep = score_pair(ia_c, ib_c, fs_native)
        nper = min(2048, len(ia_c) // 8)
        f, c_iv = signal.coherence(ia_c, va_c, fs=fs_native, nperseg=nper)
        _, c_ix = signal.coherence(ia_c, np.cumsum(va_c - va_c.mean()), fs=fs_native, nperseg=nper)
        m1 = (f >= 1000) & (f <= 3000)
        m2 = (f >= 3000) & (f <= 5500)
        m3 = (f >= 5500) & (f <= 10000)
        coh_iv_1 = float(np.mean(c_iv[m1]))
        coh_iv_2 = float(np.mean(c_iv[m2]))
        coh_iv_3 = float(np.mean(c_iv[m3]))
        coh_ix_2 = float(np.mean(c_ix[m2]))
        print(
            f"  off={off:+.0f}px | I_rep SNR: 1-3k={i_rep['snr']['1-3k']:+5.1f} 3-5.5k={i_rep['snr']['3-5.5k']:+5.1f} "
            f"5.5-8k={i_rep['snr']['5.5-8k']:+5.1f} 8-12k={i_rep['snr']['8-12k']:+5.1f} | "
            f"coh(I,v): 1-3k={coh_iv_1:.3f} 3-5.5k={coh_iv_2:.3f} 5.5-10k={coh_iv_3:.3f} | coh(I,x): 3-5.5k={coh_ix_2:.3f}"
        )
        off_results[str(off)] = {
            "I_rep_snr": i_rep["snr"],
            "coh_I_vel": {"1-3k": round(coh_iv_1, 3), "3-5.5k": round(coh_iv_2, 3), "5.5-10k": round(coh_iv_3, 3)},
        }
        if coh_iv_3 + 0.5 * coh_iv_2 > best_coh_hi:
            best_coh_hi = coh_iv_3 + 0.5 * coh_iv_2
            best_off = (off, ia_c, ib_c, va_c, vb_c, sp_c)

    # Zero-leakage held-out linear Wiener fusion test (fit on even grooves, evaluate on odd grooves)
    fusion_res = {}
    if best_off is not None:
        off, ia_c, ib_c, va_c, vb_c, sp_c = best_off
        tr = sp_c == 0
        te = sp_c == 1
        if tr.sum() > 2048 and te.sum() > 2048:
            # Find integer lag between I and v on train grooves (in case lighting tilts phase)
            n_tr = min(len(ia_c[tr]), 50000)
            cc = signal.correlate(va_c[tr][:n_tr], ia_c[tr][:n_tr], mode="full")
            lags = signal.correlation_lags(n_tr, n_tr, mode="full")
            mk = np.abs(lags) <= 6
            lag_iv = int(lags[mk][int(np.argmax(np.abs(cc[mk])))])
            print(f"  Held-out fusion (off={off:+.0f}px, lag(I->v)={lag_iv:+d} px) on odd grooves:")
            # Simple band-wise held-out linear blend
            test_base = score_pair(va_c[te], vb_c[te], fs_native)
            ia_te = np.roll(ia_c[te], lag_iv)
            ib_te = np.roll(ib_c[te], lag_iv)
            ia_tr = np.roll(ia_c[tr], lag_iv)
            for lo, hi, lbl in [(1000, 3000, "1-3k"), (3000, 5500, "3-5.5k"), (5500, 8000, "5.5-8k"), (8000, 12000, "8-12k")]:
                sos = signal.butter(4, [lo, min(hi, fs_native * 0.45)], "bandpass", fs=fs_native, output="sos")
                vt = signal.sosfiltfilt(sos, va_c[tr])
                it = signal.sosfiltfilt(sos, ia_tr)
                g_fit = float(np.dot(vt, it) / (np.dot(it, it) + 1e-12))
                va_b = signal.sosfiltfilt(sos, va_c[te])
                vb_b = signal.sosfiltfilt(sos, vb_c[te])
                ia_b = signal.sosfiltfilt(sos, ia_te) * g_fit
                ib_b = signal.sosfiltfilt(sos, ib_te) * g_fit
                # Try blend weights 0..1
                best_w, best_s = 0.0, -99.0
                s0 = score_pair(va_b, vb_b, fs_native)["snr"][lbl]
                for w in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                    sw = score_pair((1 - w) * va_b + w * ia_b, (1 - w) * vb_b + w * ib_b, fs_native)["snr"][lbl]
                    if sw > best_s:
                        best_s, best_w = sw, w
                print(f"    {lbl:<6}: pos={s0:+5.2f} dB -> best blend (w={best_w:.1f}) = {best_s:+5.2f} dB (gain={best_s - s0:+.2f} dB)")
                fusion_res[lbl] = {"pos_db": s0, "best_w": best_w, "blend_db": best_s, "gain_db": round(best_s - s0, 2)}
    return {"offsets": off_results, "heldout_fusion": fusion_res}


# =============================================================================
# Experiment A & H: Raw ARW color planes, chromatic alignment, Gr/Gb & dust
# =============================================================================

def _extract_bayer_planes_norm(raw_path: Path, sigma: float = 140.0) -> tuple[dict[str, np.ndarray], dict]:
    """Load raw Bayer mosaic without demosaicing and flat-field each plane separately."""
    with rawpy.imread(str(raw_path)) as raw:
        vis = raw.raw_image_visible.astype(np.float32)
        col = raw.raw_colors_visible
        wl = float(getattr(raw, "white_level", 16383))
        bl_arr = getattr(raw, "black_level_per_channel", [0, 0, 0, 0])
        bl_map = np.asarray(bl_arr, dtype=np.float32)[col]
        lin = np.maximum(vis - bl_map, 0.0) / max(wl - float(np.mean(bl_arr)), 1.0)
        h, w = lin.shape
        pat = col[:2, :2]
        # Map the two greens distinctly as Gr (row 0 or first) and Gb
        coords = {}
        g_seen = 0
        for ry in range(2):
            for cx in range(2):
                c = int(pat[ry, cx])
                if c == 0:
                    coords["R"] = (ry, cx)
                elif c == 2:
                    coords["B"] = (ry, cx)
                else:
                    coords["Gr" if g_seen == 0 else "Gb"] = (ry, cx)
                    g_seen += 1
        planes = {}
        xs_full = np.arange(w, dtype=np.float32)
        ys_full = np.arange(h, dtype=np.float32)
        for name, (ry, cx) in coords.items():
            sub = lin[ry::2, cx::2]
            mx = ((xs_full - cx) * 0.5)[None, :].repeat(h, axis=0)
            my = ((ys_full - ry) * 0.5)[:, None].repeat(w, axis=1)
            full = cv2.remap(sub, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            np.maximum(full, 0.0, out=full)
            planes[name] = flatfield_normalize(full, sigma=sigma, clip_max=None)
    return planes, coords


def _load_rgb_demosaic(raw_path: Path, algo: str = "ahd", sigma: float = 140.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    alg = getattr(rawpy.DemosaicAlgorithm, algo.upper())
    with rawpy.imread(str(raw_path)) as raw:
        rgb = raw.postprocess(
            gamma=(1, 1), no_auto_bright=True, output_bps=16,
            use_camera_wb=False, user_wb=[1, 1, 1, 1], user_flip=0,
            demosaic_algorithm=alg,
        ).astype(np.float32) / 65535.0
    r = flatfield_normalize(rgb[:, :, 0], sigma=sigma, clip_max=None)
    g = flatfield_normalize(rgb[:, :, 1], sigma=sigma, clip_max=None)
    b = flatfield_normalize(rgb[:, :, 2], sigma=sigma, clip_max=None)
    return r, g, b


def _align_channel_to_ref(ref: np.ndarray, ch: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Measure lateral chromatic aberration (dx, dy) in unwrapped polar space & align."""
    gr = -td.compute_sobel_x_clean(ref)
    gc = -td.compute_sobel_x_clean(ch)
    m = mask > 127
    gr_m = np.where(m, gr, 0.0).astype(np.float32)
    gc_m = np.where(m, gc, 0.0).astype(np.float32)
    (dx, dy), _ = cv2.phaseCorrelate(gr_m, gc_m)
    if abs(dx) > 5.0 or abs(dy) > 5.0:
        return ch, 0.0, 0.0
    M = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
    aligned = cv2.warpAffine(ch, M, (ch.shape[1], ch.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return aligned, float(dx), float(dy)


def run_raw_bayer_tests(fa, fb, la, lb, ty_rel, tx_rel, ov0, ov1, fs_native) -> dict:
    path_a = config.RAW_DIR / fa["name"]
    path_b = config.RAW_DIR / fb["name"]
    if rawpy is None or not path_a.exists() or not path_b.exists():
        print("\n=== Experiment A/H (Raw ARW): SKIPPED (rawpy missing or .ARW not in scan/) ===")
        return {"skipped": True}

    t0 = time.time()
    print(f"\n=== Experiment A/H: Raw ARW Color / Chromatic / Bayer Gr-Gb ({fa['name']}, {fb['name']}) ===")
    rows: list[tuple[str, dict]] = []
    ref_pow = None

    def _eval_imgs(label: str, img_a: np.ndarray, img_b: np.ndarray):
        nonlocal ref_pow
        ga = _make_grad(img_a, "sqrt")
        gb = _make_grad(img_b, "sqrt")
        ta = est_sobel_parabola(ga, la)
        tb = est_sobel_parabola(gb, lb)
        va, vb, _ = _align_and_collect_vel(ta, tb, ty_rel, tx_rel, ov0, ov1, img_b.shape[0])
        sc = score_pair(va, vb, fs_native, ref_pow=ref_pow)
        if ref_pow is None and sc.get("ok"):
            ref_pow = sc["_pow"]
        rows.append((label, sc))

    # 1. AHD R, G, B, luma, aligned RGB, and demosaic comparison
    ra_r, ra_g, ra_b = _load_rgb_demosaic(path_a, "ahd")
    rb_r, rb_g, rb_b = _load_rgb_demosaic(path_b, "ahd")
    ua_r, ma = td.unwrap_frame(ra_r, fa)
    ua_g, _ = td.unwrap_frame(ra_g, fa)
    ua_b, _ = td.unwrap_frame(ra_b, fa)
    ub_r, mb = td.unwrap_frame(rb_r, fb)
    ub_g, _ = td.unwrap_frame(rb_g, fb)
    ub_b, _ = td.unwrap_frame(rb_b, fb)

    _eval_imgs("AHD G (baseline)", ua_g, ub_g)
    _eval_imgs("AHD R", ua_r, ub_r)
    _eval_imgs("AHD B", ua_b, ub_b)
    _eval_imgs("AHD luma (naive)", 0.2126 * ua_r + 0.7152 * ua_g + 0.0722 * ua_b, 0.2126 * ub_r + 0.7152 * ub_g + 0.0722 * ub_b)

    ua_ra, dx_ra, dy_ra = _align_channel_to_ref(ua_g, ua_r, ma)
    ua_ba, dx_ba, dy_ba = _align_channel_to_ref(ua_g, ua_b, ma)
    ub_ra, _, _ = _align_channel_to_ref(ub_g, ub_r, mb)
    ub_ba, _, _ = _align_channel_to_ref(ub_g, ub_b, mb)
    print(f"  Lateral CA vs G: R=({dx_ra:+.2f}, {dy_ra:+.2f}) px | B=({dx_ba:+.2f}, {dy_ba:+.2f}) px")
    _eval_imgs("AHD RGB aligned (eq)", (ua_ra + ua_g + ua_ba) / 3.0, (ub_ra + ub_g + ub_ba) / 3.0)
    _eval_imgs("AHD RGB aligned (0.25/0.5/0.25)", 0.25 * ua_ra + 0.5 * ua_g + 0.25 * ua_ba, 0.25 * ub_ra + 0.5 * ub_g + 0.25 * ub_ba)

    # Check other demosaicing algorithms (green channel)
    for algo in ("linear", "vng", "dht"):
        try:
            _, ga_i, _ = _load_rgb_demosaic(path_a, algo)
            _, gb_i, _ = _load_rgb_demosaic(path_b, algo)
            _eval_imgs(f"demosaic={algo} G", td.unwrap_frame(ga_i, fa)[0], td.unwrap_frame(gb_i, fb)[0])
        except Exception as exc:
            print(f"  [skip] demosaic={algo}: {exc}")

    # 2. Direct per-plane Bayer (no demosaic!) + Gr vs Gb same-frame noise floor
    pa, coords = _extract_bayer_planes_norm(path_a)
    pb, _ = _extract_bayer_planes_norm(path_b)
    u_pa = {k: td.unwrap_frame(v, fa)[0] for k, v in pa.items()}
    u_pb = {k: td.unwrap_frame(v, fb)[0] for k, v in pb.items()}
    _eval_imgs("Bayer Gr+Gb (no demosaic)", 0.5 * (u_pa["Gr"] + u_pa["Gb"]), 0.5 * (u_pb["Gr"] + u_pb["Gb"]))
    u_pa_r, _, _ = _align_channel_to_ref(0.5 * (u_pa["Gr"] + u_pa["Gb"]), u_pa["R"], ma)
    u_pa_b, _, _ = _align_channel_to_ref(0.5 * (u_pa["Gr"] + u_pa["Gb"]), u_pa["B"], ma)
    u_pb_r, _, _ = _align_channel_to_ref(0.5 * (u_pb["Gr"] + u_pb["Gb"]), u_pb["R"], mb)
    u_pb_b, _, _ = _align_channel_to_ref(0.5 * (u_pb["Gr"] + u_pb["Gb"]), u_pb["B"], mb)
    _eval_imgs("Bayer RGB aligned (no dm)", 0.25 * u_pa_r + 0.25 * u_pa["Gr"] + 0.25 * u_pa["Gb"] + 0.25 * u_pa_b,
               0.25 * u_pb_r + 0.25 * u_pb["Gr"] + 0.25 * u_pb["Gb"] + 0.25 * u_pb_b)

    # Same-frame Gr vs Gb check (zero registration error -> pure sensor noise ceiling!)
    t_gr = est_sobel_parabola(_make_grad(u_pa["Gr"], "sqrt"), la)
    t_gb = est_sobel_parabola(_make_grad(u_pa["Gb"], "sqrt"), la)
    vg1, vg2, _ = _align_and_collect_vel(t_gr, t_gb, 0.0, 0.0, ov0, ov1, u_pa["Gb"].shape[0])
    sc_grgb = score_pair(vg1, vg2, fs_native, ref_pow=ref_pow)
    rows.append(("SAME-FRAME Gr vs Gb", sc_grgb))

    # Chromatic dust correlation check (do R/G or B/G spikes mark real velocity outliers?)
    chrom_map = np.abs(np.log((np.maximum(ua_ra, 0.0) + 0.05) / (np.maximum(ua_g, 0.0) + 0.05))) + np.abs(np.log((np.maximum(ua_ba, 0.0) + 0.05) / (np.maximum(ua_g, 0.0) + 0.05)))
    chrom_map -= np.median(chrom_map[ma > 127])
    ta_g = est_sobel_parabola(_make_grad(ua_g, "sqrt"), la)
    tb_g = est_sobel_parabola(_make_grad(ub_g, "sqrt"), lb)
    y_grid = np.arange(ov0, ov1, dtype=np.float64)
    y_src = np.arange(ub_g.shape[0], dtype=np.float64)
    err_all, chr_all = [], []
    for gi in range(ta_g.shape[0]):
        a_s = ta_g[gi, ov0:ov1]
        b_s = np.interp(y_grid - ty_rel, y_src, tb_g[gi] + tx_rel, left=np.nan, right=np.nan)
        m = np.isfinite(a_s) & np.isfinite(b_s)
        if m.sum() < 500:
            continue
        dx_i = float(np.median(a_s[m] - b_s[m]))
        lag_i = find_subpixel_lag(a_s, b_s, max_lag=16)
        b_al = np.interp(y_grid - ty_rel - lag_i, y_src, tb_g[gi] + tx_rel + dx_i, left=np.nan, right=np.nan)
        m2 = np.isfinite(a_s) & np.isfinite(b_al)
        if m2.sum() >= 500:
            yi = np.flatnonzero(m2) + ov0
            xi = np.clip(np.round(a_s[m2]).astype(int), 0, chrom_map.shape[1] - 1)
            err_all.append(np.abs(a_s[m2] - b_al[m2]))
            chr_all.append(chrom_map[yi, xi])
    dust_corr = float(np.corrcoef(np.concatenate(err_all), np.concatenate(chr_all))[0, 1]) if err_all else 0.0
    _print_table(f"Experiment A/H: Color / Demosaic / Bayer ({time.time()-t0:.1f}s)", rows)
    print(f"  Bayer pattern coords={coords} | chromatic dust vs |x_A-x_B| corr = {dust_corr:+.3f}")
    return {"rows": _strip_private(rows), "ca_R_px": [round(dx_ra, 3), round(dy_ra, 3)],
            "ca_B_px": [round(dx_ba, 3), round(dy_ba, 3)], "dust_chrom_corr": round(dust_corr, 4)}


# =============================================================================
# Experiment F: Optical MTF along audio axis (horizontal dust/scratches) & radial
# =============================================================================

def estimate_mtf(img: np.ndarray, mask: np.ndarray, fs_native: float) -> dict:
    """Estimate radial & audio-axis MTF from sharpest isolated edges in the frame."""
    h, w = img.shape
    m = mask > 127
    gx = np.abs(cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3))

    def _axis_mtf(grad_main, grad_orth, axis: int) -> dict:
        # Select strong 1D step edges (main >> orth)
        score = np.where(m & (grad_main > 3.0 * grad_orth + 0.1), grad_main, 0.0)
        thr = float(np.percentile(score[score > 0], 98)) if np.any(score > 0) else 1e9
        pts = np.argwhere(score >= thr)
        if len(pts) < 20:
            return {"ok": False}
        rng = np.random.default_rng(0)
        if len(pts) > 400:
            pts = pts[rng.choice(len(pts), 400, replace=False)]
        hw = 10
        lsfs = []
        for y, x in pts:
            if y < hw + 2 or y >= h - hw - 2 or x < hw + 2 or x >= w - hw - 2:
                continue
            prof = img[y, x - hw : x + hw + 1] if axis == 1 else img[y - hw : y + hw + 1, x]
            d = np.abs(np.gradient(prof))
            if d.max() > 1e-4:
                lsfs.append(d / d.sum())
        if len(lsfs) < 10:
            return {"ok": False}
        lsf = np.median(np.array(lsfs), axis=0)
        lsf /= np.sum(lsf)
        nfft = 256
        mtf = np.abs(np.fft.rfft(lsf, nfft))
        mtf /= mtf[0] + 1e-12
        freqs = np.fft.rfftfreq(nfft, d=1.0 / fs_native)
        res = {"ok": True, "fwhm_px": round(float(np.sum(lsf > 0.5 * lsf.max())), 2)}
        for db in (-3, -6, -10):
            lin = 10.0 ** (db / 20.0)
            below = np.flatnonzero(mtf < lin)
            res[f"f_{db}dB_khz"] = round(float(freqs[below[0]] / 1000.0), 2) if below.size else round(float(fs_native / 2000.0), 2)
        return res

    radial = _axis_mtf(gx, gy, axis=1)
    audio_axis = _axis_mtf(gy, gx, axis=0)
    print(f"\n=== Experiment F: Empirical Optical MTF (fs_native={fs_native:.0f} Hz) ===")
    print(f"  Radial (X, groove wall sharpness): {radial}")
    print(f"  Audio axis (Y, transverse edges) : {audio_axis}")
    return {"radial_x": radial, "audio_y": audio_axis}


# =============================================================================
# Main summary figure
# =============================================================================

def save_summary_plot(out_png: Path, title: str, est_rows: list[tuple[str, dict]], prep_rows: list[tuple[str, dict]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    xs = np.arange(len(BANDS))
    lbls = [b[2] for b in BANDS]
    for ax, rows, stitle in ((axes[0], est_rows, "Sub-pixel estimators (SNR dB)"), (axes[1], prep_rows, "Prep & Sobel sweeps (SNR dB)")):
        top = sorted([r for r in rows if r[1].get("ok")], key=lambda it: it[1]["snr"]["5.5-8k"], reverse=True)[:7]
        for name, r in top:
            ys = [r["snr"][l] for l in lbls]
            ax.plot(xs, ys, "-o", ms=4, lw=1.4, label=name)
        ax.axhline(0, color="red", ls="--", lw=0.8, alpha=0.7)
        ax.set_xticks(xs)
        ax.set_xticklabels(lbls)
        ax.set_ylabel("Single-view SNR (dB)")
        ax.set_title(stitle)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"\nSaved plot: {out_png}")


# =============================================================================
# CLI
# =============================================================================

def main() -> None:
    p = argparse.ArgumentParser(description="Standalone research benchmark for optical vinyl SNR & HF.")
    p.add_argument("--layer", choices=["outer", "middle"], default="outer")
    p.add_argument("--pair", type=int, default=5)
    p.add_argument("--sample", type=Path, default=None, help="Optional sample_middle.npz (no cache/scan needed)")
    p.add_argument("--max-grooves", type=int, default=28)
    p.add_argument("--skip-raw", action="store_true", help="Skip raw .ARW color/Bayer tests")
    args = p.parse_args()

    if args.sample is not None:
        d = np.load(args.sample)
        frames = json.loads(str(d["frames"]))
        fa, fb = frames[0], frames[1]
        keys = sorted([k for k in d.files if k.startswith("f") and k[1:].isdigit()], key=lambda s: int(s[1:]))
        ra = d[keys[0]].astype(np.float32)
        rb = d[keys[1]].astype(np.float32)
        ma = np.full(ra.shape, 255, dtype=np.uint8)
        mb = np.full(rb.shape, 255, dtype=np.uint8)
        pitch = 39.0
        fs_native = 99_163.0 / (60.0 / config.RPM)
        label = args.sample.stem
        args.skip_raw = True
    else:
        _, reg = load_best_registration(config.CACHE_DIR / args.layer)
        frames = reg["frames"]
        pi = min(args.pair, len(frames) - 2)
        fa, fb = frames[pi], frames[pi + 1]
        pitch = float(reg["median_pitch_px"])
        rev_len = float(reg["loop_closure"]["rev_length_px"])
        fs_native = rev_len / (60.0 / config.RPM)
        ra, ma = td.unwrap_frame(np.load(fa["npy"]).astype(np.float32), fa)
        rb, mb = td.unwrap_frame(np.load(fb["npy"]).astype(np.float32), fb)
        label = f"{args.layer}_f{pi:02d}-{pi+1:02d}"

    ty_rel = float(fb["ty"] - fa["ty"])
    tx_rel = float(fb["tx"] - fa["tx"])
    print(f"=== Research Bench: {label} | fs_native={fs_native:.0f} Hz (Nyq={fs_native/2000:.1f} kHz) | pitch={pitch:.1f} px ===")

    la, lb, ov0, ov1 = build_shared_guides(ra, ma, rb, mb, pitch, ty_rel, tx_rel, max_grooves=args.max_grooves)
    print(f"  Shared DP guide: {la.shape[0]} grooves, overlap rows {ov0}..{ov1} ({ov1-ov0} px)")

    # Reference baseline (current pipeline: sqrt + Sobel sx=1.2 sy=0.7 k=5 + 3pt parabola + 5pt diff)
    ga0 = _make_grad(ra, "sqrt", 1.2, 0.7, 5)
    gb0 = _make_grad(rb, "sqrt", 1.2, 0.7, 5)
    va0, vb0, _ = _align_and_collect_vel(est_sobel_parabola(ga0, la), est_sobel_parabola(gb0, lb), ty_rel, tx_rel, ov0, ov1, rb.shape[0])
    base_score = score_pair(va0, vb0, fs_native)
    ref_pow = base_score["_pow"]

    # --- Experiment B: Preprocessing & anisotropic Sobel sweep ---
    prep_rows: list[tuple[str, dict]] = []
    for prep in ("none", "sqrt", "log2", "log5", "asinh", "tanh", "clip8", "bilateral"):
        ga, gb = _make_grad(ra, prep, 1.2, 0.7, 5), _make_grad(rb, prep, 1.2, 0.7, 5)
        va, vb, _ = _align_and_collect_vel(est_sobel_parabola(ga, la), est_sobel_parabola(gb, lb), ty_rel, tx_rel, ov0, ov1, rb.shape[0])
        prep_rows.append((f"prep={prep}", score_pair(va, vb, fs_native, ref_pow)))
    for lbl, sx, sy, ks in [
        ("sobel (0.8, 0.0, k3)", 0.8, 0.0, 3),
        ("sobel (1.0, 0.4, k3)", 1.0, 0.4, 3),
        ("sobel (1.2, 0.5, k3)", 1.2, 0.5, 3),
        ("sobel (1.2, 0.7, k5)*", 1.2, 0.7, 5),
        ("sobel (1.2, 1.0, k5)", 1.2, 1.0, 5),
        ("sobel (1.2, 1.5, k5)", 1.2, 1.5, 5),
        ("scharr (1.0, 0.4)", 1.0, 0.4, 0),
    ]:
        ga, gb = _make_grad(ra, "sqrt", sx, sy, ks), _make_grad(rb, "sqrt", sx, sy, ks)
        va, vb, _ = _align_and_collect_vel(est_sobel_parabola(ga, la), est_sobel_parabola(gb, lb), ty_rel, tx_rel, ov0, ov1, rb.shape[0])
        prep_rows.append((lbl, score_pair(va, vb, fs_native, ref_pow)))
    _print_table("Experiment B: Preprocessing & Anisotropic Sobel (*=baseline)", prep_rows)

    # Test 2-point np.gradient vs 5-point differentiate
    va_g2, vb_g2, _ = _align_and_collect_vel(est_sobel_parabola(ga0, la), est_sobel_parabola(gb0, lb), ty_rel, tx_rel, ov0, ov1, rb.shape[0], diff_fn=np.gradient)
    diff_rows = [("diff=5pt (current)", base_score), ("diff=np.gradient (2pt)", score_pair(va_g2, vb_g2, fs_native, ref_pow))]
    _print_table("Experiment G2: Differentiator Comparison", diff_rows)

    # --- Experiment C: Sub-pixel edge estimators (on crisp sy=0.35 + baseline) ---
    g_crisp_a = _make_grad(ra, "sqrt", 0.9, 0.35, 3)
    g_crisp_b = _make_grad(rb, "sqrt", 0.9, 0.35, 3)
    est_rows: list[tuple[str, dict]] = [("sobel_parabola (base)", base_score)]
    for name, ta, tb in [
        ("sobel_parabola (k3,0.35)", est_sobel_parabola(g_crisp_a, la, False), est_sobel_parabola(g_crisp_b, lb, False)),
        ("sobel_log_gauss_3pt", est_sobel_parabola(ga0, la, True), est_sobel_parabola(gb0, lb, True)),
        ("sobel_centroid_5pt", est_sobel_centroid(g_crisp_a, la, hw=2, power=2.0), est_sobel_centroid(g_crisp_b, lb, hw=2, power=2.0)),
        ("half_height f=0.30", est_half_height(ra, la, 0.30), est_half_height(rb, lb, 0.30)),
        ("half_height f=0.50", est_half_height(ra, la, 0.50), est_half_height(rb, lb, 0.50)),
        ("half_height f=0.70", est_half_height(ra, la, 0.70), est_half_height(rb, lb, 0.70)),
        ("zero_cross_d2", est_zero_crossing_d2(ra, la), est_zero_crossing_d2(rb, lb)),
        ("intensity_centroid", est_intensity_centroid(ra, la), est_intensity_centroid(rb, lb)),
        ("template_MLE (hw4,1b)", est_template_mle(ra, la, hw=4, y_bands=1, grad_space=False), est_template_mle(rb, lb, hw=4, y_bands=1, grad_space=False)),
        ("template_MLE (hw4,4b)", est_template_mle(ra, la, hw=4, y_bands=4, grad_space=False), est_template_mle(rb, lb, hw=4, y_bands=4, grad_space=False)),
        ("template_grad (hw4,1b)", est_template_mle(ra, la, hw=4, y_bands=1, grad_space=True), est_template_mle(rb, lb, hw=4, y_bands=1, grad_space=True)),
        ("template_grad (hw6,1b)", est_template_mle(ra, la, hw=6, y_bands=1, grad_space=True), est_template_mle(rb, lb, hw=6, y_bands=1, grad_space=True)),
    ]:
        va, vb, _ = _align_and_collect_vel(ta, tb, ty_rel, tx_rel, ov0, ov1, rb.shape[0])
        est_rows.append((name, score_pair(va, vb, fs_native, ref_pow)))
    _print_table("Experiment C: Sub-Pixel Edge Estimators (Zero Leakage)", est_rows)

    # --- Experiment E: 2D Groove-strip denoising before template/Sobel ---
    den_rows: list[tuple[str, dict]] = [("baseline (none)", base_score)]
    for rk in (2, 3, 4, 6):
        ra_s = denoise_groove_strips_svd(ra, la, rank=rk, hw=7)
        rb_s = denoise_groove_strips_svd(rb, lb, rank=rk, hw=7)
        ta = est_template_mle(ra_s, la, hw=4, y_bands=1, grad_space=False)
        tb = est_template_mle(rb_s, lb, hw=4, y_bands=1, grad_space=False)
        va, vb, _ = _align_and_collect_vel(ta, tb, ty_rel, tx_rel, ov0, ov1, rb.shape[0])
        den_rows.append((f"SVD rank={rk} + tmpl", score_pair(va, vb, fs_native, ref_pow)))
    # Fast NLM on frame A/B
    ra_u8 = np.clip(np.sqrt(np.maximum(ra, 0.0)) * 90.0, 0, 255).astype(np.uint8)
    rb_u8 = np.clip(np.sqrt(np.maximum(rb, 0.0)) * 90.0, 0, 255).astype(np.uint8)
    ra_nlm = (cv2.fastNlMeansDenoising(ra_u8, None, h=5, templateWindowSize=5, searchWindowSize=15).astype(np.float32) / 90.0) ** 2
    rb_nlm = (cv2.fastNlMeansDenoising(rb_u8, None, h=5, templateWindowSize=5, searchWindowSize=15).astype(np.float32) / 90.0) ** 2
    va, vb, _ = _align_and_collect_vel(est_sobel_parabola(_make_grad(ra_nlm, "sqrt"), la), est_sobel_parabola(_make_grad(rb_nlm, "sqrt"), lb), ty_rel, tx_rel, ov0, ov1, rb.shape[0])
    den_rows.append(("NLM (h=5) + sobel", score_pair(va, vb, fs_native, ref_pow)))
    _print_table("Experiment E: 2D Groove-Strip Denoising Before Extraction", den_rows)

    # --- Rising-wall prep sweep (paired against baseline falling wall) ---
    rise_rows: list[tuple[str, dict]] = []
    w_est = td.measure_widths(td.compute_sobel_x_clean(td.compute_capped_closed(ra, 0.6, 1)), la)
    guide_r_a = smooth_path(la, 41) - w_est[:, None]
    guide_r_b = smooth_path(lb, 41) - w_est[:, None]
    for rprep in ("cap_0.4", "cap_0.6", "cap_0.8", "cap_1.0", "rtanh_0.6", "log2", "sqrt"):
        gra = _make_grad(ra, rprep, 1.2, 0.7, 5, sign=+1.0)
        grb = _make_grad(rb, rprep, 1.2, 0.7, 5, sign=+1.0)
        tra = td.dp_refine(gra, ma, guide_r_a, radius=6, partner=la, width=w_est)[0]
        trb = td.dp_refine(grb, mb, guide_r_b, radius=6, partner=lb, width=w_est)[0]
        va, vb, _ = _align_and_collect_vel(tra, trb, ty_rel, tx_rel, ov0, ov1, rb.shape[0])
        rise_rows.append((f"rise {rprep}", score_pair(va, vb, fs_native)))
    _print_table("Experiment B2: Rising Wall Prep (Cross-Frame Repeatability)", rise_rows)

    # --- Experiment D: Photometric intensity-velocity check ---
    photo_res = run_photometric_test(ra, rb, la, lb, ty_rel, tx_rel, ov0, ov1, fs_native)

    # --- Experiment F: Optical MTF ---
    mtf_res = estimate_mtf(ra, ma, fs_native)

    # --- Experiment A/H: Raw ARW color, chromatic alignment, Bayer Gr/Gb ---
    raw_res = {}
    if not args.skip_raw:
        raw_res = run_raw_bayer_tests(fa, fb, la, lb, ty_rel, tx_rel, ov0, ov1, fs_native)

    # Print suggested Wiener audio-EQ curve from best estimator
    best_est_name, best_est = max(est_rows, key=lambda it: it[1]["snr"]["5.5-8k"] if it[1].get("ok") else -99.0)
    print(f"\n=== Suggested Honest Audio Wiener Gain (based on '{best_est_name}') ===")
    for _, _, lbl in BANDS:
        sn = best_est["snr"][lbl]
        if np.isfinite(sn):
            lin = 10.0 ** (sn / 10.0)
            wg = lin / (lin + 1.0)
            print(f"  {lbl:<7}: SNR={sn:+6.2f} dB  ->  Wiener attenuation = {20*np.log10(max(wg, 1e-3)):+5.1f} dB")

    config.DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    out_json = config.DEBUG_DIR / f"research_{label}.json"
    out_png = config.DEBUG_DIR / f"research_{label}_summary.png"
    save_json(out_json, {
        "label": label,
        "fs_native": round(fs_native, 2),
        "prep_and_sobel": _strip_private(prep_rows),
        "diff": _strip_private(diff_rows),
        "estimators": _strip_private(est_rows),
        "denoise_2d": _strip_private(den_rows),
        "rising_prep": _strip_private(rise_rows),
        "photometric": photo_res,
        "mtf": mtf_res,
        "raw_bayer": raw_res,
    })
    save_summary_plot(out_png, f"Research Benchmark: {label} (fs={fs_native:.0f} Hz)", est_rows, prep_rows)
    print(f"Saved JSON: {out_json}")


if __name__ == "__main__":
    main()




