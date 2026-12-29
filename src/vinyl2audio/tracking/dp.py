from __future__ import annotations

import ctypes
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

from vinyl2audio.dsp_utils import fill_nans_1d
from vinyl2audio.tracking import constants as _C

_POOL_STATE = threading.local()
_MAX_WORKERS = max(1, min(8, os.cpu_count() or 1))


def _load_viterbi_lib():
    so_path = Path(__file__).parent / "_native" / "libdp_viterbi.so"
    if not so_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        fn = lib.dp_viterbi_f32
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        fn.restype = ctypes.c_int
        return fn
    except OSError:
        return None


_DP_VITERBI_C = _load_viterbi_lib()


def _solve_viterbi_numpy(
    cost: np.ndarray,
    table: np.ndarray,
    dg: np.ndarray,
    reach: int,
) -> np.ndarray:
    h, n, ns = cost.shape
    width_s = 2 * reach + 1
    back = np.zeros((h, n, ns), dtype=np.int8)
    acc = cost[0].copy()
    padded = np.full((n, ns + 2 * reach), 1e9, dtype=np.float32)
    views = np.lib.stride_tricks.sliding_window_view(padded, width_s, axis=1)  # (K, S, width_s)
    cand = np.empty((n, ns, width_s), dtype=np.float32)
    cand_flat = cand.reshape(n * ns, width_s)
    ar_ns = np.arange(n * ns, dtype=np.intp)
    row_min = np.empty((n, 1), dtype=np.float32)
    for y in range(1, h):
        padded[:, reach : reach + ns] = acc
        np.add(views, table[dg[y]][:, None, :], out=cand)
        best = cand.argmin(axis=2)
        back[y] = best - reach
        np.add(cand_flat[ar_ns, best.ravel()].reshape(n, ns), cost[y], out=acc)
        acc.min(axis=1, out=row_min[:, 0])
        acc -= row_min

    state = np.empty((h, n), dtype=np.int32)
    state[-1] = acc.argmin(axis=1)
    ar_n = np.arange(n)
    ns_hi = ns - 1
    for y in range(h - 1, 0, -1):
        nxt = state[y] + back[y, ar_n, state[y]]
        np.maximum(nxt, 0, out=nxt)
        np.minimum(nxt, ns_hi, out=nxt)
        state[y - 1] = nxt
    return state


def _solve_viterbi(
    cost: np.ndarray,
    table: np.ndarray,
    dg: np.ndarray,
    reach: int,
) -> np.ndarray:
    if _DP_VITERBI_C is not None:
        h, n, ns = cost.shape
        cost_c = np.ascontiguousarray(cost, dtype=np.float32)
        table_c = np.ascontiguousarray(table, dtype=np.float32)
        dg_c = np.ascontiguousarray(dg, dtype=np.int32)
        state = np.empty((h, n), dtype=np.int32)
        rc = _DP_VITERBI_C(
            cost_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            table_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dg_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            state.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(h),
            ctypes.c_int32(n),
            ctypes.c_int32(ns),
            ctypes.c_int32(reach),
        )
        if rc == 0:
            return state
    return _solve_viterbi_numpy(cost, table, dg, reach)


def fill_rows(a: np.ndarray) -> np.ndarray:
    """Fill NaN gaps along each row; an all-NaN row becomes zeros."""
    return np.stack([fill_nans_1d(r) for r in a]) if len(a) else a.copy()


def median_filter_rows(arr: np.ndarray, size: int) -> np.ndarray:
    """Apply 1D median_filter(size=(1, size)) along each row, threaded when >= 8 rows."""
    if arr.shape[0] < 8 or _MAX_WORKERS <= 1 or getattr(_POOL_STATE, "active", False):
        return ndimage.median_filter(arr, size=(1, size), mode="nearest")
    n_workers = min(_MAX_WORKERS, arr.shape[0])
    chunks = [c for c in np.array_split(arr, n_workers, axis=0) if c.shape[0] > 0]

    def _run_chunk(chunk: np.ndarray) -> np.ndarray:
        _POOL_STATE.active = True
        try:
            return ndimage.median_filter(chunk, size=(1, size), mode="nearest")
        finally:
            _POOL_STATE.active = False

    with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        parts = list(ex.map(_run_chunk, chunks))
    return np.concatenate(parts, axis=0)


def smooth_path(a: np.ndarray, size: int) -> np.ndarray:
    return median_filter_rows(fill_rows(a), size)

def dp_refine(
    grad: np.ndarray,
    mask: np.ndarray,
    guide: np.ndarray,
    radius: int = 7,
    partner: np.ndarray | None = None,
    width: np.ndarray | None = None,
    width_tol: float = 3.0,
    width_beta: float = 0.06,
    min_width: float = 7.0,
    lam: float = 0.10,
    mu: float = 0.07,
    max_step: int = 3,
    half_sep: int = _C.DEFAULT_HALF_SEP,
    off_cost: float = 0.004,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Viterbi search for the best path of each wall within +/-radius of `guide`.

    Unlike a row-by-row tracker, one bright speck cannot pull the path away: the
    whole frame is optimised at once, with a cost on every sideways step. With
    `partner` (the opposite wall) the groove width is also constrained.

    Returns (x, confidence, edge_hit_fraction_per_groove).
    """
    h, w = grad.shape
    k = guide.shape[0]
    x_out = np.full((k, h), np.nan)
    conf = np.zeros((k, h))
    hits = np.zeros(k)
    act = np.flatnonzero(np.isfinite(guide).any(axis=1))
    if act.size == 0:
        return x_out, conf, hits

    gd = fill_rows(guide[act])
    g_int = np.clip(np.round(gd), 2, w - 3).astype(np.int32).T  # (h, K)
    n = act.size
    offs = np.arange(-radius, radius + 1, dtype=np.int32)
    ns = offs.size
    rows = np.arange(h)

    xs = g_int[:, :, None] + offs[None, None, :]  # (h, K, S)
    xc = np.clip(xs, 2, w - 3)
    gv = grad[rows[:, None, None], xc]

    near = grad[rows[:, None, None], np.clip(g_int[:, :, None] + np.arange(-2, 3), 2, w - 3)].max(axis=2)
    g_ref = np.maximum(np.median(near, axis=0), 1e-6).astype(np.float32)  # (K,)

    cost = -np.clip(gv / g_ref[None, :, None], -0.5, 1.5).astype(np.float32)
    cost += (off_cost * offs.astype(np.float32) ** 2)[None, None, :]

    # never cross into a neighbouring groove
    lo = np.full((h, n), 2.0)
    hi = np.full((h, n), w - 3.0)
    if n > 1:
        mids = 0.5 * (g_int[:, :-1] + g_int[:, 1:])
        lo[:, 1:] = mids + half_sep - 2
        hi[:, :-1] = mids - half_sep + 2
    cost[(xs < lo[:, :, None]) | (xs > hi[:, :, None])] += 50.0

    if partner is not None and width is not None:
        pt = partner[act].T  # (h, K)
        wd = pt[:, :, None] - xs
        excess = np.maximum(np.abs(wd - width[act][None, :, None]) - width_tol, 0.0)
        pen = width_beta * excess**2 + 3.0 * (wd < min_width)
        cost += np.where(np.isfinite(wd), pen, 0.0).astype(np.float32)

    # transition penalty, indexed by (guide step, state step)
    dg = np.clip(np.diff(g_int, axis=0, prepend=g_int[:1]), -3, 3) + 3  # (h, K) in 0..6
    steps = np.arange(-max_step - 3, max_step + 4)  # previous_state - current_state
    table = np.empty((7, steps.size), dtype=np.float32)
    for i, d in enumerate(range(-3, 4)):
        move = np.abs(d - steps)
        table[i] = np.where(move <= max_step, lam * move + mu * move**2, 1e4)
    reach = max_step + 3
    state = _solve_viterbi(cost, table, dg, reach)

    x_int = np.clip(g_int + offs[state], 2, w - 3)
    yy = rows[:, None]
    gl, gc, gr = grad[yy, x_int - 1], grad[yy, x_int], grad[yy, x_int + 1]
    den = gl - 2.0 * gc + gr
    delta = np.zeros_like(gc, dtype=np.float64)
    np.divide(0.5 * (gl - gr), den, out=delta, where=den < -1e-9)
    x = (x_int + np.clip(delta, -0.5, 0.5)).T  # (K, h)

    strength = np.clip(gc / g_ref[None, :], 0.0, 1.0).T
    dev = np.abs(x - median_filter_rows(x, 31))
    c = (0.05 + strength) / (1.0 + (dev / 1.5) ** 4)
    if partner is not None and width is not None:
        wd = partner[act] - x
        excess = np.abs(wd - width[act][:, None]) - width_tol
        c /= 1.0 + (np.nan_to_num(np.maximum(excess, 0.0)) / 2.0) ** 2

    inside = (mask[yy, x_int] > 127).T
    x_out[act] = np.where(inside, x, np.nan)
    conf[act] = np.where(inside, c, 0.0)
    edge = ((state == 0) | (state == ns - 1)).T & inside
    hits[act] = edge.sum(axis=1) / np.maximum(inside.sum(axis=1), 1)
    return x_out, conf, hits
