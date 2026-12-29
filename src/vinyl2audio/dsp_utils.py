from __future__ import annotations

import numpy as np
from scipy import signal
from scipy import linalg


def fill_nans_1d(x: np.ndarray) -> np.ndarray:
    m = np.isfinite(x)
    if np.all(m):
        return x
    if not np.any(m):
        return np.zeros_like(x)
    out = x.copy()
    idx = np.arange(len(x))
    out[~m] = np.interp(idx[~m], idx[m], x[m])
    return out

def find_subpixel_lag_and_corr(a: np.ndarray, b: np.ndarray, max_lag: int = 16) -> tuple[float, float]:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 120:
        return 0.0, 0.0
    a, b = a[m], b[m]
    t = np.linspace(-1.0, 1.0, len(a))
    a_hp = a - np.polyval(np.polyfit(t, a, 1), t)
    b_hp = b - np.polyval(np.polyfit(t, b, 1), t)
    a_hp -= np.mean(a_hp)
    b_hp -= np.mean(b_hp)
    denom_n = float(np.sqrt(np.dot(a_hp, a_hp) * np.dot(b_hp, b_hp)))
    if np.std(a_hp) < 1e-6 or np.std(b_hp) < 1e-6 or denom_n < 1e-12:
        return 0.0, 0.0
    corr = signal.correlate(a_hp, b_hp, mode="full")
    lags = signal.correlation_lags(len(a_hp), len(b_hp), mode="full")
    keep = np.abs(lags) <= max_lag
    ck, lk = corr[keep], lags[keep]
    idx = int(np.argmax(ck))
    best_lag = float(lk[idx])
    best_ncc = float(ck[idx] / denom_n)
    # Fractional refinement by direct correlation search: parabolic interpolation
    # of the correlation peak is biased by ~0.06 px on oversampled periodic signals.
    n = len(a_hp)
    edge = min(int(max_lag) + 2, n // 4)
    if n - 2 * edge >= 120:
        idx_arr = np.arange(n, dtype=np.float64)
        sl = slice(edge, n - edge) if edge > 0 else slice(None)
        aa = a_hp[sl]
        aa_norm = float(np.sqrt(np.dot(aa, aa))) + 1e-12

        def _corr(lag: float) -> float:
            bb = np.interp(idx_arr[sl] - lag, idx_arr, b_hp)
            return float(np.dot(aa, bb) / (aa_norm * (np.sqrt(np.dot(bb, bb)) + 1e-12)))

        refined = best_lag
        for step, span in ((0.1, 1.0), (0.01, 0.1)):
            cand = refined + np.arange(-span, span + 1e-9, step)
            vals = [_corr(float(c)) for c in cand]
            bi = int(np.argmax(vals))
            refined = float(cand[bi])
            best_ncc = float(vals[bi])
        return refined, best_ncc
    if 0 < idx < len(ck) - 1:
        yl, yc, yr = float(ck[idx - 1]), float(ck[idx]), float(ck[idx + 1])
        denom = yl - 2.0 * yc + yr
        if abs(denom) > 1e-12:
            best_lag += float(np.clip(0.5 * (yl - yr) / denom, -0.5, 0.5))
    return best_lag, best_ncc

def find_subpixel_lag(a: np.ndarray, b: np.ndarray, max_lag: int = 16) -> float:
    return find_subpixel_lag_and_corr(a, b, max_lag=max_lag)[0]

def ar_fit(x: np.ndarray, order: int) -> np.ndarray:
    """Prediction-error filter [1, a1..ap] by the autocorrelation method."""
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(x * np.hanning(n), nfft)
    r = np.fft.irfft(np.abs(spec) ** 2, nfft)[: order + 1]
    if r[0] <= 1e-20:
        return np.concatenate([[1.0], np.zeros(order)])
    r[0] *= 1.0 + 1e-6
    a = linalg.solve_toeplitz(r[:order], r[1 : order + 1])
    return np.concatenate([[1.0], -a])

def lsar_interpolate(x: np.ndarray, bad: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Replace x[bad] by the values that minimise the AR prediction error."""
    p = len(a) - 1
    idx = np.flatnonzero(bad)
    if idx.size == 0:
        return x
    b = np.correlate(a, a, mode="full")  # lags -p..p
    z = np.pad(np.where(bad, 0.0, x), p)
    out = x.copy()
    cuts = np.flatnonzero(np.diff(idx) > p) + 1
    for u in np.split(idx, cuts):
        lo, hi = int(u[0]), int(u[-1]) + 1
        # z[lo : hi+2p] is x[lo-p : hi+p] with unknowns zeroed
        c = np.convolve(z[lo : hi + 2 * p], b, mode="valid")
        lag = np.abs(u[:, None] - u[None, :])
        mat = np.where(lag <= p, b[p + np.minimum(lag, p)], 0.0)
        mat[np.diag_indices_from(mat)] += 1e-9 * b[p]
        try:
            out[u] = linalg.solve(mat, -c[u - lo], assume_a="pos")
        except (linalg.LinAlgError, ValueError):
            good = np.flatnonzero(~bad)
            out[u] = np.interp(u, good, x[good])
    return out

def limit_runs(bad: np.ndarray, max_run: int) -> np.ndarray:
    """Drop flagged runs longer than max_run (too long to reconstruct honestly)."""
    edges = np.flatnonzero(np.diff(bad.astype(np.int8), prepend=0, append=0))
    for s, e in zip(edges[::2], edges[1::2]):
        if e - s > max_run:
            bad[s:e] = False
    return bad
