from __future__ import annotations

import numpy as np
from scipy import signal
from scipy import ndimage
from scipy import special

_NFFT, _HOP = 2048, 512


import logging

log = logging.getLogger(__name__)


def stft(x: np.ndarray, sr: int) -> np.ndarray:
    return signal.stft(x, fs=sr, nperseg=_NFFT, noverlap=_NFFT - _HOP)[2]

def istft(spec: np.ndarray, sr: int, n: int) -> np.ndarray:
    y = signal.istft(spec, fs=sr, nperseg=_NFFT, noverlap=_NFFT - _HOP)[1]
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))

def estimate_noise_psd(power: np.ndarray, sr: int, profile: tuple[float, float] | None = None) -> np.ndarray:
    """
    Noise power per (freq, time). With a profile (seconds of a silent passage) the
    noise is taken from there; otherwise it is the running 10th percentile over
    about 6 s, which follows the change in surface noise from outer to inner grooves.
    """
    nf, nt = power.shape
    if profile is not None:
        t0, t1 = int(profile[0] * sr / _HOP), int(profile[1] * sr / _HOP)
        if t1 - t0 >= 8 and t0 < nt:
            psd = np.median(power[:, t0 : min(t1, nt)], axis=1) / np.log(2.0)
            return np.repeat(psd[:, None], nt, axis=1)
        log.warning(f"    [WARN] noise profile {profile} too short; using automatic estimate.")
    step = max(1, int(sr / _HOP))  # about 1 s
    centers, vals = [], []
    for s in range(0, nt, step):
        lo, hi = max(0, s - 3 * step), min(nt, s + 4 * step)
        vals.append(np.percentile(power[:, lo:hi], 10, axis=1) / -np.log(0.9))
        centers.append(0.5 * (s + min(nt, s + step)))
    vals = ndimage.median_filter(np.array(vals).T, size=(9, 1))
    it = np.arange(nt)
    return np.stack([np.interp(it, centers, row) for row in vals])

def denoise(x: np.ndarray, sr: int, reduce_db: float, profile: tuple[float, float] | None = None) -> np.ndarray:
    """MMSE log-spectral-amplitude suppressor with decision-directed SNR and a gain floor."""
    if reduce_db <= 0 or len(x) < 4 * _NFFT:
        return x
    spec = stft(x, sr)
    power = np.abs(spec) ** 2
    noise = estimate_noise_psd(power, sr, profile) + 1e-20
    g_min = 10.0 ** (-reduce_db / 20.0)
    gain = np.empty_like(power)
    prev = np.ones(power.shape[0])
    for t in range(power.shape[1]):
        gamma = np.minimum(power[:, t] / noise[:, t], 1e3)
        xi = np.maximum(0.97 * prev + 0.03 * np.maximum(gamma - 1.0, 0.0), 0.03)
        v = np.maximum(gamma * xi / (1.0 + xi), 1e-6)
        g = np.minimum(xi / (1.0 + xi) * np.exp(0.5 * special.exp1(v)), 1.0)
        prev = g * g * gamma
        gain[:, t] = np.maximum(g, g_min)
    gain = ndimage.uniform_filter1d(gain, 3, axis=0)
    return istft(spec * gain, sr, len(x))
