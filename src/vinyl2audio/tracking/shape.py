from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from vinyl2audio.tracking import constants as _C
from vinyl2audio.tracking.dp import _MAX_WORKERS, _POOL_STATE, dp_refine, smooth_path


def match_shape(
    rot: np.ndarray, mask: np.ndarray, loc: np.ndarray, radius: int = 7, band: int = 10,
    shape_half_widths: tuple[int, ...] = _C.SHAPE_HALF_WIDTHS,
) -> np.ndarray:
    """
    Re-locate one wall by matching the brightness profile across the groove around it,
    instead of following a single edge: the glint is grainy, and an edge hops from grain
    to grain. The profile is the median over `band` neighbouring grooves of this photo;
    the result is the average over several patch widths.
    """
    img = np.sqrt(np.maximum(rot, 0.0)).astype(np.float32)
    h, w = img.shape
    out = loc.copy()
    act = np.flatnonzero(np.isfinite(loc).any(axis=1))
    if act.size == 0:
        return out
    guide = smooth_path(loc, 201)
    row_idx = np.arange(50, h - 50, 7)
    groups = np.array_split(act, max(1, int(round(act.size / band))))
    abort = threading.Event()

    def _process_group(grp: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        if abort.is_set():
            return None
        _POOL_STATE.active = True
        try:
            gd = guide[grp].astype(np.float64)
            gd[~np.isfinite(loc[grp]).any(axis=1)] = np.nan
            c0 = max(0, int(np.nanmin(gd)) - radius - 14)
            c1 = min(w, int(np.nanmax(gd)) + radius + 15)
            sub_loc = loc[grp][:, row_idx]
            ys_grid = np.broadcast_to(row_idx[None, :], sub_loc.shape)
            acc = 0.0
            for hw in shape_half_widths:
                if abort.is_set():
                    return None
                offs = np.arange(-hw, hw + 1)
                valid = np.isfinite(sub_loc) & (sub_loc > hw + 2) & (sub_loc < w - hw - 3)
                ys_v = ys_grid[valid]
                xs_v = sub_loc[valid]
                xi_v = xs_v.astype(np.intp)
                ok_m = mask[ys_v, xi_v] > 127
                ys_v = ys_v[ok_m]
                xs_v = xs_v[ok_m]
                xi_v = xi_v[ok_m]
                if xs_v.size < 200:
                    abort.set()
                    return None  # too little to learn a profile from: keep the edge track
                fr = (xs_v - xi_v)[:, None]
                idx = xi_v[:, None] + offs[None, :]
                v0 = img[ys_v[:, None], idx]
                v1 = img[ys_v[:, None], idx + 1]
                patches = (v0 * (1.0 - fr) + v1 * fr).astype(np.float32)
                templ = np.median(patches, axis=0).astype(np.float32)
                padded = cv2.copyMakeBorder(img[:, c0:c1], 0, 0, hw, hw, cv2.BORDER_REFLECT)
                score = cv2.matchTemplate(padded, templ[None, :], cv2.TM_CCOEFF_NORMED)
                acc = acc + score
            new = dp_refine(acc / len(shape_half_widths), mask[:, c0:c1], gd - c0, radius=radius, lam=0.3, mu=0.2)[0] + c0
            return grp, np.where(np.isfinite(new) & np.isfinite(loc[grp]), new, loc[grp])
        finally:
            _POOL_STATE.active = False

    n_workers = min(_MAX_WORKERS, len(groups))
    if n_workers <= 1:
        results = [_process_group(g) for g in groups]
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_process_group, groups))

    if abort.is_set():
        return loc
    for res in results:
        if res is not None:
            grp, vals = res
            out[grp] = vals
    return out


