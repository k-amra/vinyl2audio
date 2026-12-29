from __future__ import annotations

import numpy as np
from scipy import signal
from scipy import ndimage
from vinyl2audio.dsp_utils import ar_fit, limit_runs, lsar_interpolate


def ar_declick(
    v: np.ndarray,
    k: float,
    order: int = 32,
    block: int = 8192,
    max_run: int = 200,
    grow: int = 2,
    max_frac: float = 0.04,
    near_k: float | None = None,
    reach: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Block-wise AR click removal. A sample is a click when BOTH the forward and the
    backward prediction errors exceed k robust sigmas, which localises the event
    instead of smearing it over the model order. Returns (repaired, flag_mask).

    With near_k (< k), damage found at k makes the detector more sensitive within
    `reach` samples of it: scratches and dirt come in clusters, and the rest of
    the signal keeps the cautious threshold.
    """
    n = len(v)
    out = v.astype(np.float64).copy()
    flags = np.zeros(n, dtype=bool)
    if n < 4 * order:
        return out, flags
    pad = order + 8
    for s0 in range(0, n, block):
        s1 = min(n, s0 + block)
        if s1 - s0 < 4 * order:
            s0 = max(0, n - block)
        lo, hi = max(0, s0 - pad), min(n, s1 + pad)
        seg = v[lo:hi].astype(np.float64)
        work = seg.copy()
        bad = np.zeros(len(seg), dtype=bool)
        for _ in range(2):  # second pass: model refitted on the cleaned block
            mu = float(np.mean(work))
            a = ar_fit(work - mu, order)
            ef = np.abs(signal.lfilter(a, [1.0], seg - mu))
            eb = np.abs(signal.lfilter(a, [1.0], (seg - mu)[::-1]))[::-1]
            d = np.minimum(ef, eb)
            d[:order] = 0.0
            d[-order:] = 0.0
            clean = np.abs(signal.lfilter(a, [1.0], work - mu))[order:]
            sigma = 1.4826 * float(np.median(clean)) + 1e-12
            thr = k * sigma
            while np.mean(d > thr) > max_frac:
                thr *= 1.3
            core = d > thr
            if not core.any():
                break
            if near_k is not None and near_k < k and reach > 0:
                near = ndimage.maximum_filter1d(core.astype(np.uint8), 2 * reach + 1).astype(bool)
                core = core | (near & (d > near_k * sigma))
            bad = ndimage.binary_dilation(core, iterations=grow) if grow > 0 else core
            bad[:8] = False
            bad[-8:] = False
            bad = limit_runs(bad, max_run)
            work = lsar_interpolate(seg - mu, bad, a) + mu
        out[s0:s1] = work[s0 - lo : s1 - lo]
        flags[s0:s1] = bad[s0 - lo : s1 - lo]
    return out, flags

def declick(
    v: np.ndarray, fs: float, k: float, near_k: float | None = None, near_ms: float = 2.0
) -> tuple[np.ndarray, float]:
    """Repair isolated clicks in a velocity signal. Returns (repaired, repaired_pct)."""
    if len(v) < 256:
        return v, 0.0
    out, flags = ar_declick(
        v, k, order=32, max_run=max(16, int(fs * 0.0015)), near_k=near_k, reach=int(fs * near_ms / 1000.0))
    return out, 100.0 * float(flags.mean())

def decrackle(v: np.ndarray, fs: float, k: float) -> tuple[np.ndarray, float]:
    """Second, more sensitive pass restricted to very short events (dense surface crackle)."""
    if len(v) < 256:
        return v, 0.0
    out, flags = ar_declick(v, k, order=24, block=4096, max_run=8, grow=1, max_frac=0.05)
    return out, 100.0 * float(flags.mean())
