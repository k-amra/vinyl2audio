from __future__ import annotations

import numpy as np
from scipy import signal
import warnings
from vinyl2audio.dsp_utils import find_subpixel_lag, find_subpixel_lag_and_corr


import logging

log = logging.getLogger(__name__)


def detect_music_grooves_frame0(
    gx_pos: np.ndarray,
    mask: np.ndarray,
    median_pitch: float,
    use_rim_cut: bool = True,
    min_peak_dist_frac: float = 0.45,
) -> np.ndarray:
    """Detect all music grooves left-to-right on frame 0, stopping before the wide gap to the outer rim."""
    h, w = gx_pos.shape
    y0, y1 = int(h * 0.40), int(h * 0.60)
    m_band = mask[y0:y1] > 127
    valid_cols = m_band.mean(axis=0) > 0.7
    g_band = np.where(m_band, gx_pos[y0:y1], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # columns outside the mask are all-NaN
        prof = np.nanmedian(g_band, axis=0)
    prof = np.nan_to_num(prof, nan=0.0)
    prof[~valid_cols] = 0.0
    prom = max(float(np.std(prof[valid_cols])) * 0.85, 1e-4)
    min_dist = max(12, int(round(median_pitch * min_peak_dist_frac)))
    peaks, _ = signal.find_peaks(prof, prominence=prom, distance=min_dist)
    peaks = peaks[(peaks > 20) & (peaks < w - 20) & valid_cols[peaks]]

    keep = []
    stopped_at = None
    for i, p in enumerate(peaks):
        gap = float(p - peaks[i - 1]) if i > 0 else 0.0
        if use_rim_cut and i > 0 and p > w * 0.62 and gap > 2.8 * median_pitch:
            stopped_at = (float(p), gap)
            break
        keep.append(float(p))

    # Rescue weak grooves dropped by the std-based prominence: unclipped specular
    # spikes inflate np.std(prof) (FLATFIELD_CLIP=None), pushing real but faint
    # grooves below threshold and leaving 66-126 px gaps. Re-detect at a robust
    # MAD-based prominence and accept only peaks inside wide gaps of the base set
    # (genuine missed grooves split ~80 px gaps; close doubles in ~40 px gaps are
    # rejected). Rim-cut range is preserved: rescue only between kept base peaks.
    if len(keep) >= 2:
        pv = prof[valid_cols]
        robust = 1.4826 * float(np.median(np.abs(pv - np.median(pv))))
        prom_low = max(0.85 * robust, 1e-4)
        if prom_low < prom:
            low_peaks, _ = signal.find_peaks(prof, prominence=prom_low, distance=min_dist)
            low_peaks = low_peaks[(low_peaks > 20) & (low_peaks < w - 20) & valid_cols[low_peaks]]
            keep_arr = np.array(keep)
            gap_thresh = max(55.0, 1.6 * median_pitch)
            rescued = []
            for p in low_peaks:
                if np.min(np.abs(keep_arr - p)) <= 2.0:
                    continue
                prev = keep_arr[keep_arr < p]
                nxt = keep_arr[keep_arr > p]
                if prev.size and nxt.size and float(nxt[0] - prev[-1]) > gap_thresh:
                    rescued.append(float(p))
            if rescued:
                log.info(f"  [detect] rescued {len(rescued)} weak grooves in wide gaps (prom {prom_low:.2f} vs base {prom:.2f})")
                keep = sorted(keep + rescued)
    if stopped_at is not None:
        log.info(f"  [detect] kept {len(keep)}/{len(peaks)} peaks (rim cut at x={stopped_at[0]:.0f}, gap={stopped_at[1]:.1f} px)")
    else:
        log.info(f"  [detect] kept {len(keep)}/{len(peaks)} peaks (no rim cut triggered)")
    return np.array(keep, dtype=np.float64)

def home_from_matrix(mat: np.ndarray, y_lo: int, y_hi: int, tx_eff: float, median_pitch: float) -> np.ndarray:
    """Robust per-groove baseline across an overlap/window so anchors aren't biased by one row."""
    k, n_cols = mat.shape
    c0, c1 = max(0, y_lo), min(n_cols, y_hi)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        xs = np.nanmedian(mat[:, c0:c1], axis=1) - tx_eff
    finite = np.where(np.isfinite(xs))[0]
    if len(finite) == 0:
        raise RuntimeError(f"Matrix has no finite grooves in rows {c0}..{c1}.")
    for i in range(k):
        if not np.isfinite(xs[i]):
            nearest = finite[int(np.argmin(np.abs(finite - i)))]
            xs[i] = xs[nearest] + (i - nearest) * median_pitch
    return xs

def seeds_from_matrix(
    mat: np.ndarray, y_row: int, tx_eff: float, w: int, median_pitch: float, clip: bool = True
) -> np.ndarray:
    k, n_cols = mat.shape
    y0 = max(0, y_row - 10)
    y1 = min(n_cols, y_row + 11)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        xs = np.nanmedian(mat[:, y0:y1], axis=1) - tx_eff
    finite = np.where(np.isfinite(xs))[0]
    if len(finite) == 0:
        raise RuntimeError(f"Matrix has no finite grooves around global row y={y_row}; seam overlap failed.")
    for i in range(k):
        if not np.isfinite(xs[i]):
            nearest = finite[int(np.argmin(np.abs(finite - i)))]
            xs[i] = xs[nearest] + (i - nearest) * median_pitch
    return np.clip(xs, 2.0, w - 3.0) if clip else xs

def check_seam_groove_shift(
    mat_f: np.ndarray, loc_f: np.ndarray, tx_eff: float, ty_eff: float, median_pitch: float
) -> tuple[int, float]:
    """Check if loc_f locked onto groove k + dk_err instead of k."""
    k, total_len = mat_f.shape
    h = loc_f.shape[1]
    ov0 = max(0, int(np.ceil(ty_eff)))
    ov1 = min(total_len, int(np.floor(ty_eff + h - 1)) + 1)
    if ov1 - ov0 < 300:
        return 0, 0.0
    y_grid = np.arange(ov0, ov1, dtype=np.float64)
    y_eval = y_grid - ty_eff
    y_src = np.arange(h, dtype=np.float64)

    best_dk, best_ncc, best_dx = 0, -1.0, 0.0
    step = max(1, k // 24)
    for dk in (-2, -1, 0, 1, 2):
        nccs, dxs = [], []
        for i in range(k // 5, k, step):
            j = i + dk
            if not (0 <= j < k):
                continue
            a = mat_f[i, ov0:ov1]
            b = np.interp(y_eval, y_src, loc_f[j] + tx_eff, left=np.nan, right=np.nan)
            m = np.isfinite(a) & np.isfinite(b)
            if m.sum() >= 250:
                _, ncc = find_subpixel_lag_and_corr(a, b, max_lag=24)
                nccs.append(ncc)
                dxs.append(float(np.median(a[m] - b[m])))
        if len(nccs) >= 6:
            mn = float(np.median(nccs))
            if mn > best_ncc + (0.04 if dk != 0 else 0.0):
                best_ncc = mn
                best_dk = dk
                best_dx = float(np.median(dxs))
    if best_dk != 0 and (best_ncc < 0.25 or abs(best_dx) > 3.0 * median_pitch):
        return 0, 0.0
    return best_dk, best_dx

def estimate_seam_shifts(
    mat: np.ndarray,
    local_mat: np.ndarray,
    tx_eff: float,
    ty_eff: float,
) -> tuple[list[float], list[float]]:
    """
    D7 fix: interpolate local_mat onto the exact unrounded global row grid
    (y_grid - ty_eff) so the measured lag adds directly to ty_eff with zero
    +/-0.5 px rounding bias per seam.
    """
    k, total_len = mat.shape
    h = local_mat.shape[1]
    ov0 = max(0, int(np.ceil(ty_eff)))
    ov1 = min(total_len, int(np.floor(ty_eff + h - 1)) + 1)
    if ov1 - ov0 < 200:
        return [], []

    y_grid = np.arange(ov0, ov1, dtype=np.float64)
    y_src = np.arange(h, dtype=np.float64)
    y_eval = y_grid - ty_eff

    dxs, lags = [], []
    for i in range(k):
        old_s = mat[i, ov0:ov1]
        new_s = np.interp(y_eval, y_src, local_mat[i] + tx_eff, left=np.nan, right=np.nan)
        m = np.isfinite(old_s) & np.isfinite(new_s)
        if m.sum() < 200:
            continue
        dxs.append(float(np.median(old_s[m] - new_s[m])))
        if m.sum() >= 300:
            lag = find_subpixel_lag(old_s, new_s, max_lag=12)
            if abs(lag) < 11.5:
                lags.append(lag)
    return dxs, lags

def write_matrix_frame(mat: np.ndarray, local_mat: np.ndarray, tx_eff: float, ty_eff: float, fade_hw: int = 80) -> np.ndarray:
    k, h = local_mat.shape
    y_lo = max(0, int(np.ceil(ty_eff)))
    y_hi = int(np.floor(ty_eff + h - 1))
    if y_hi < y_lo:
        return mat
    need_len = y_hi + 2
    if mat.shape[1] < need_len:
        pad = np.full((k, need_len - mat.shape[1] + 8000), np.nan, dtype=np.float64)
        mat = np.concatenate([mat, pad], axis=1)

    y_grid = np.arange(y_lo, y_hi + 1, dtype=np.float64)
    y_src = np.arange(h, dtype=np.float64)
    y_eval = y_grid - ty_eff
    g0 = int(y_grid[0])
    g1 = int(y_grid[-1])

    for i in range(k):
        row_new = np.interp(y_eval, y_src, local_mat[i] + tx_eff, left=np.nan, right=np.nan)
        row_old = mat[i, g0 : g1 + 1]
        both = np.isfinite(row_old) & np.isfinite(row_new)
        if not np.any(both):
            put = np.isfinite(row_new) & (~np.isfinite(row_old))
            mat[i, g0 : g1 + 1][put] = row_new[put]
            continue
        b_idx = np.where(both)[0]
        ov_mid = int((b_idx[0] + b_idx[-1]) // 2)
        hw = min(fade_hw, max(8, int((b_idx[-1] - b_idx[0]) // 2)))
        s0, s1 = max(int(b_idx[0]), ov_mid - hw), min(int(b_idx[-1]), ov_mid + hw)
        if s1 > s0:
            w = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, s1 - s0 + 1)))
            old_b = row_old[s0 : s1 + 1]
            new_b = row_new[s0 : s1 + 1]
            ok_b = np.isfinite(old_b) & np.isfinite(new_b)
            blended = np.where(ok_b, (1.0 - w) * old_b + w * new_b, np.where(np.isfinite(new_b), new_b, old_b))
            mat[i, g0 + s0 : g0 + s1 + 1] = blended
        after = np.isfinite(row_new[s1 + 1 :])
        mat[i, g0 + s1 + 1 : g1 + 1][after] = row_new[s1 + 1 :][after]
    return mat
