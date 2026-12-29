from __future__ import annotations

import numpy as np
from scipy import ndimage
import warnings
from vinyl2audio.dsp_utils import fill_nans_1d, find_subpixel_lag_and_corr
from vinyl2audio.tracking import constants as _C
from vinyl2audio.tracking.dp import fill_rows, smooth_path


def taper(h: int, ramp: int = 400) -> np.ndarray:
    ramp = min(ramp, h // 4)
    t = np.ones(h)
    if ramp > 1:
        r = 0.5 - 0.5 * np.cos(np.pi * (np.arange(ramp) + 0.5) / ramp)
        t[:ramp] = r
        t[-ramp:] = r[::-1]
    return 0.02 + 0.98 * t

def row_quality(views: list[dict], key: str) -> np.ndarray:
    """
    Reliability versus row position inside a photo. Lighting angle varies across a
    frame, so the same rows are noisy in every shot; weight them down.
    """
    h = max(v[key].shape[1] for v in views)
    rough = np.full((len(views), h), np.nan)
    for n, v in enumerate(views):
        d2 = np.abs(np.diff(v[key], n=2, axis=1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rough[n, 1 : 1 + d2.shape[1]] = np.nanmedian(np.minimum(d2, 2.0), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        prof = np.nanmean(rough, axis=0)
    prof = ndimage.uniform_filter1d(fill_nans_1d(prof), 301, mode="nearest") + 1e-6
    return np.clip((np.median(prof) / prof) ** 2, 0.2, 3.0)

def seam_corrections(views: list[dict], pitch: float, key: str = "f") -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Per-groove residual (dx, dy) correction for each frame as a function of row.

    Adjacent frames are compared groove by groove. Half of the disagreement is
    given to each side and interpolated across the frame, so views line up in
    their overlaps without adding any cumulative drift to the time base.
    """
    n = len(views)
    k = views[0][key].shape[0]
    seams: list[tuple[np.ndarray, np.ndarray, float] | None] = []
    for i in range(n - 1):
        a, b = views[i], views[i + 1]
        lo = max(int(np.ceil(a["ty"])), int(np.ceil(b["ty"])), 0)
        hi = min(int(np.floor(a["ty"] + a[key].shape[1] - 1)), int(np.floor(b["ty"] + b[key].shape[1] - 1)))
        if hi - lo < 600:
            seams.append(None)
            continue
        grid = np.arange(lo, hi, dtype=np.float64)
        dx, lag, pos = np.full(k, np.nan), np.full(k, np.nan), np.full(k, np.nan)
        for g in range(k):
            sa = np.interp(grid - a["ty"], np.arange(a[key].shape[1]), a[key][g] + a["tx"])
            sb = np.interp(grid - b["ty"], np.arange(b[key].shape[1]), b[key][g] + b["tx"])
            m = np.isfinite(sa) & np.isfinite(sb)
            if m.sum() < 400:
                continue
            dx[g] = float(np.median(sa[m] - sb[m]))
            pos[g] = float(np.median(sa[m]))
            val, ncc = find_subpixel_lag_and_corr(sa, sb, max_lag=8)
            if ncc > 0.5 and abs(val) < 7.5:
                lag[g] = val
        ok = np.isfinite(lag)
        lag_fit = np.zeros(k)
        if ok.sum() >= 6:
            use = ok.copy()
            for _ in range(3):
                p = np.polyfit(pos[use], lag[use], 1)
                res = np.abs(lag - np.polyval(p, pos))
                use = ok & (res < max(0.5, 2.5 * float(np.median(res[ok]))))
                if use.sum() < 4:
                    break
            lag_fit = np.clip(np.nan_to_num(np.polyval(p, pos)), -4.0, 4.0)
        elif ok.any():
            lag_fit[:] = float(np.nanmedian(lag))
        med_dx = float(np.nanmedian(dx)) if np.isfinite(dx).any() else 0.0
        dx = np.clip(np.where(np.isfinite(dx), dx, med_dx), -1.5, 1.5)
        seams.append((dx, lag_fit, 0.5 * (lo + hi)))

    out = []
    zero = np.zeros(k)
    for i, v in enumerate(views):
        h = v[key].shape[1]
        top = seams[i - 1] if i > 0 else None
        bot = seams[i] if i < n - 1 else None
        y_top = top[2] - v["ty"] if top else 0.0
        y_bot = bot[2] - v["ty"] if bot else float(h - 1)
        t = np.clip((np.arange(h) - y_top) / max(y_bot - y_top, 1.0), 0.0, 1.0)
        dx_t, lg_t = (0.5 * top[0], 0.5 * top[1]) if top else (zero, zero)
        dx_b, lg_b = (-0.5 * bot[0], -0.5 * bot[1]) if bot else (zero, zero)
        out.append((dx_t[:, None] * (1 - t) + dx_b[:, None] * t, lg_t[:, None] * (1 - t) + lg_b[:, None] * t))
    return out

def arbitrate(
    placed: list[tuple[int, np.ndarray, np.ndarray]], first: np.ndarray, conflict: np.ndarray
) -> list[np.ndarray]:
    """
    Where two photos put a wall far apart, one of them is wrong and averaging them
    (or flipping between them sample by sample) is worse than either. Pick one
    photo for the whole stretch: the confident one that best continues the path
    seen where there is no dispute.
    """
    cols = np.arange(first.shape[1])
    base = np.stack([
        np.interp(cols, cols[::4], ndimage.median_filter(r[::4], 101, mode="nearest"))
        for r in fill_rows(np.where(conflict, np.nan, first))
    ])
    scores = []
    best = np.zeros_like(first, dtype=np.float32)
    for g0, xs, ws in placed:
        sl = slice(g0, g0 + xs.shape[1])
        dev = np.where(np.isfinite(xs), np.abs(xs - base[:, sl]), 0.0)
        dev = ndimage.uniform_filter1d(np.minimum(dev, 20.0), 401, axis=1, mode="nearest")
        sc = ndimage.uniform_filter1d(ws, 401, axis=1, mode="nearest") / (1.0 + (dev / 3.0) ** 2)
        sc[ws <= 0] = 0.0
        scores.append(sc)
        best[:, sl] = np.maximum(best[:, sl], sc)
    out = []
    for (g0, xs, ws), sc in zip(placed, scores):
        sl = slice(g0, g0 + xs.shape[1])
        near = ndimage.uniform_filter1d(conflict[:, sl].astype(np.float32), 201, axis=1, mode="nearest")
        keep = (sc / np.maximum(best[:, sl], 1e-12)) ** 8
        out.append(ws * (1.0 - np.minimum(4.0 * near, 1.0) * (1.0 - keep)))
    return out

def fuse_views(views: list[dict], n_cols: int, pitch: float, conflict_px: float = _C.CONFLICT_PX) -> dict:
    """Confidence-weighted, outlier-resistant average of every photo that saw each row."""
    k = views[0]["f"].shape[0]
    result: dict = {}
    for key, ckey, name in (("f", "cf", "fall"), ("r", "cr", "rise")):
        quality = row_quality(views, key)
        corr = seam_corrections(views, pitch, key)  # each wall gets its own alignment
        placed: list[tuple[int, np.ndarray, np.ndarray]] = []
        for v, (dxc, lgc) in zip(views, corr):
            h = v[key].shape[1]
            base = taper(h) * quality[:h]
            g0 = max(0, int(np.ceil(v["ty"])) - 4)
            g1 = min(n_cols, int(np.floor(v["ty"] + h)) + 5)
            grid = np.arange(g0, g1, dtype=np.float64)
            xs = np.full((k, g1 - g0), np.nan, dtype=np.float32)
            ws = np.zeros((k, g1 - g0), dtype=np.float32)
            src = np.arange(h, dtype=np.float64)
            for g in range(k):
                yg = src + v["ty"] + lgc[g]
                val = v[key][g] + v["tx"] + dxc[g]
                xs[g] = np.interp(grid, yg, val, left=np.nan, right=np.nan)
                ws[g] = np.interp(grid, yg, v[ckey][g] * base, left=0.0, right=0.0)
            ws[~np.isfinite(xs)] = 0.0
            ws[np.isfinite(xs)] = np.maximum(ws[np.isfinite(xs)], 1e-4)
            placed.append((g0, xs, ws))

        vmin = np.full((k, n_cols), np.inf, dtype=np.float32)
        vmax = np.full((k, n_cols), -np.inf, dtype=np.float32)
        count = np.zeros((k, n_cols), dtype=np.int8)
        for g0, xs, ws in placed:
            sl = slice(g0, g0 + xs.shape[1])
            vmin[:, sl] = np.fmin(vmin[:, sl], xs)
            vmax[:, sl] = np.fmax(vmax[:, sl], xs)
            count[:, sl] += np.isfinite(xs)
        with np.errstate(all="ignore"):
            disagree = (count >= 2) & ((vmax - vmin) > 2.5)
            conflict = (count >= 2) & ((vmax - vmin) > conflict_px)

        def _accumulate(ref: np.ndarray | None, weights: list[np.ndarray]):
            sw = np.zeros((k, n_cols))
            swx = np.zeros((k, n_cols))
            for (g0, xs, _), ws in zip(placed, weights):
                sl = slice(g0, g0 + xs.shape[1])
                wt = ws.astype(np.float64)
                x0 = np.nan_to_num(xs).astype(np.float64)
                if ref is not None:
                    wt = wt / (1.0 + ((x0 - ref[:, sl]) / 1.5) ** 4)
                sw[:, sl] += wt
                swx[:, sl] += wt * x0
            with np.errstate(all="ignore"):
                return np.where(sw > 0, swx / sw, np.nan)

        weights = [ws for _, _, ws in placed]
        if conflict.any():
            weights = arbitrate(placed, _accumulate(None, weights), conflict)
        first = _accumulate(None, weights)
        fused = _accumulate(smooth_path(first, 15), weights)
        result[name] = fused
        result[name + "_disagree"] = disagree
        result[name + "_views"] = float(count[count > 0].mean()) if (count > 0).any() else 0.0
    return result
