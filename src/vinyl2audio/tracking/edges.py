from __future__ import annotations

import numpy as np
import cv2
from scipy import ndimage
from vinyl2audio.tracking import constants as _C
from vinyl2audio.tracking.dp import smooth_path, dp_refine


def compute_sobel_x_clean(img: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.2, sigmaY=0.7)
    return cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=5)

def compute_capped_closed(img: np.ndarray, cap: float, close_w: int) -> np.ndarray:
    """Turn each double-peaked groove into one solid pulse so neither wall can jump into the V-bottom."""
    capped = np.minimum(img, cap)
    if close_w >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (close_w | 1, 1))
        capped = cv2.morphologyEx(capped, cv2.MORPH_CLOSE, k)
    return capped

def compute_rise_image(img: np.ndarray, cap: float, close_w: int, prep: str = "cap") -> np.ndarray:
    """Rising-wall highlight compression: hard 'cap' (current) or smooth 'tanh'."""
    if prep == "tanh":
        out = np.tanh(np.maximum(img, 0.0) / max(float(cap), 0.1)).astype(np.float32)
        if close_w >= 3:
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (close_w | 1, 1))
            out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k)
        return out
    return compute_capped_closed(img, cap, close_w)

def track_fixed_noncrossing(
    grad_pos: np.ndarray,
    mask: np.ndarray,
    seeds: np.ndarray,
    y_seed: int,
    search_r: int,
    track_r: int | None = None,
    pred_alpha: float = 0.20,
    refine_grad: np.ndarray | None = None,
    refine_r: int = 2,
    half_sep: int = _C.DEFAULT_HALF_SEP,
    return_stats: bool = False,
    dp: bool = True,
):
    """
    Track a FIXED ordered array of K grooves simultaneously row-by-row with strict
    non-crossing bounds so NO groove can ever swap neighbors, merge, or lose its ID.
    """
    h, w = grad_pos.shape
    k = len(seeds)
    out = np.full((k, h), np.nan, dtype=np.float64)
    empty_stats = {
        "edge_hit_pct": 0.0,
        "bound_hit_pct": 0.0,
        "weak_pct": 0.0,
        "per_groove_edge_hit_pct": [],
    }
    if k == 0:
        return (out, empty_stats) if return_stats else out
    if not np.all(np.isfinite(seeds)):
        raise ValueError("Non-finite seed passed to track_fixed_noncrossing")

    # Tighten snapping strip so steep modulation isn't blurred over +/-8 rows
    ys0, ys1 = max(0, y_seed - 2), min(h, y_seed + 3)
    strip = grad_pos[ys0:ys1].mean(axis=0)
    snapped = np.clip(seeds.copy(), 2.0, w - 3.0)
    for i in range(k):
        lo_n = 1 if i == 0 else int(np.ceil(0.5 * (snapped[i - 1] + snapped[i]))) + half_sep
        hi_n = w - 2 if i == k - 1 else int(np.floor(0.5 * (snapped[i] + snapped[i + 1]))) - half_sep
        x0 = max(lo_n, int(round(snapped[i])) - search_r)
        x1 = min(hi_n, int(round(snapped[i])) + search_r)
        if x1 >= x0:
            xm = int(np.clip(round(snapped[i]), 0, w - 1))
            if mask[y_seed, xm] > 127:
                snapped[i] = float(x0 + int(np.argmax(strip[x0 : x1 + 1])))

    track_r = search_r if track_r is None else track_r
    offsets = np.arange(-track_r, track_r + 1, dtype=np.int32)[None, :]
    max_best_idx = 2 * track_r
    ar_k = np.arange(k, dtype=np.int32)
    lo_b = np.empty(k, dtype=np.int32)
    hi_b = np.empty(k, dtype=np.int32)

    edge_hits = np.zeros(k, dtype=np.int64)
    bound_hits = np.zeros(k, dtype=np.int64)
    weak_rows = np.zeros(k, dtype=np.int64)
    valid_rows = np.zeros(k, dtype=np.int64)
    alpha = float(np.clip(pred_alpha, 0.05, 1.0))
    r_offs = np.arange(-refine_r, refine_r + 1, dtype=np.int32)[None, :] if (refine_grad is not None and refine_r > 0) else None

    def _run_dir(ys_iter, x_init: np.ndarray) -> None:
        x_pred = x_init.copy()
        for y in ys_iter:
            xi = np.clip(np.round(x_pred).astype(np.int32), 1, w - 2)
            lo_b[0] = 1
            hi_b[-1] = w - 2
            if k > 1:
                mids = 0.5 * (x_pred[:-1] + x_pred[1:])
                lo_b[1:] = np.clip(np.ceil(mids).astype(np.int32) + half_sep, 1, w - 2)
                hi_b[:-1] = np.clip(np.floor(mids).astype(np.int32) - half_sep, 1, w - 2)
            idx_mat = np.clip(xi[:, None] + offsets, 1, w - 2)
            valid_col = (idx_mat >= lo_b[:, None]) & (idx_mat <= hi_b[:, None])
            vals = np.where(valid_col, grad_pos[y, idx_mat], -1e9)
            best = np.argmax(vals, axis=1)
            max_v = vals[ar_k, best]
            x_int = idx_mat[ar_k, best]

            # Stage 2: refine on sharp uncapped gradient in a tight +/-refine_r band
            # anchored on the outer edge (blocks the inner V-bottom 7-8 px away).
            if r_offs is not None and refine_grad is not None:
                r_idx = np.clip(x_int[:, None] + r_offs, 1, w - 2)
                r_valid = (r_idx >= lo_b[:, None]) & (r_idx <= hi_b[:, None])
                r_vals = np.where(r_valid, refine_grad[y, r_idx], -1e9)
                r_best = np.argmax(r_vals, axis=1)
                r_max = r_vals[ar_k, r_best]
                x_ref = np.where(r_max > 0.0, r_idx[ar_k, r_best], x_int)
                g_par = refine_grad
            else:
                x_ref = x_int
                g_par = grad_pos

            yl = g_par[y, x_ref - 1].astype(np.float64)
            yc = g_par[y, x_ref].astype(np.float64)
            yr = g_par[y, x_ref + 1].astype(np.float64)
            denom = yl - 2.0 * yc + yr
            delta = np.zeros(k, dtype=np.float64)
            np.divide(0.5 * (yl - yr), denom, out=delta, where=np.abs(denom) > 1e-12)
            delta = np.clip(delta, -0.5, 0.5)
            x_cur = x_ref.astype(np.float64) + delta

            in_mask = (mask[y, xi] > 127) & (mask[y, x_ref] > 127)
            good_peak = in_mask & (max_v > 0.0)
            valid_rows[:] += in_mask
            weak_rows[:] += in_mask & (~good_peak)
            if track_r > 0:
                is_edge = good_peak & ((best == 0) | (best == max_best_idx))
                edge_hits[:] += is_edge
                bound_hits[:] += good_peak & (~is_edge) & ((x_int == lo_b) | (x_int == hi_b))

            x_next = np.where(good_peak, x_cur, x_pred)
            x_pred = (1.0 - alpha) * x_pred + alpha * x_next
            out[:, y] = np.where(in_mask, x_next, np.nan)

    _run_dir(range(y_seed, h), snapped)
    if y_seed > 0:
        s_up = np.where(np.isfinite(out[:, y_seed]), out[:, y_seed], snapped)
        _run_dir(range(y_seed - 1, -1, -1), s_up)

    if dp:
        # the row-by-row path only serves as a guide for the global search
        out = dp_refine(grad_pos, mask, smooth_path(np.where(np.isfinite(out), out, np.nan), 41), half_sep=half_sep)[0]
    if not return_stats:
        return out
    tot = max(int(valid_rows.sum()), 1)
    per_g = np.where(valid_rows > 0, 100.0 * edge_hits / np.maximum(valid_rows, 1), 0.0)
    stats = {
        "edge_hit_pct": round(100.0 * float(edge_hits.sum()) / tot, 3),
        "bound_hit_pct": round(100.0 * float(bound_hits.sum()) / tot, 3),
        "weak_pct": round(100.0 * float(weak_rows.sum()) / tot, 3),
        "per_groove_edge_hit_pct": [round(float(v), 3) for v in per_g],
    }
    return out, stats

def measure_widths(
    grad_rise: np.ndarray, fall: np.ndarray, prev: np.ndarray | None = None,
    wall_width: float = _C.WALL_WIDTH,
) -> np.ndarray:
    """Per-groove distance from the falling wall to the rising edge, from the median edge profile."""
    h, w = grad_rise.shape
    k = fall.shape[0]
    ds = np.arange(8, 19)
    rows = np.arange(0, h, 4)
    meas = np.full(k, np.nan)
    for i in range(k):
        f = fall[i, rows]
        ok = np.isfinite(f)
        if ok.sum() < 100:
            continue
        xq = np.clip(np.round(f[ok][:, None] - ds[None, :]).astype(int), 0, w - 1)
        prof = np.median(grad_rise[rows[ok][:, None], xq], axis=0)
        j = int(np.argmax(prof))
        if 0 < j < len(ds) - 1 and prof[j] > 0:
            yl, yc, yr = prof[j - 1], prof[j], prof[j + 1]
            den = yl - 2 * yc + yr
            off = 0.5 * (yl - yr) / den if den < 0 else 0.0
            meas[i] = ds[j] + float(np.clip(off, -0.5, 0.5))
    base = float(np.nanmedian(meas)) if np.isfinite(meas).any() else wall_width
    meas = np.where(np.isfinite(meas) & (np.abs(meas - base) <= 3.0), meas, base)
    meas = ndimage.median_filter(meas, size=5, mode="nearest")
    if prev is None:
        return meas
    return 0.7 * prev + 0.3 * meas
