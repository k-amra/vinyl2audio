from __future__ import annotations

import numpy as np
from scipy import signal
from scipy import ndimage
from vinyl2audio.audio.denoise import estimate_noise_psd, istft, stft


def best_mono(left: np.ndarray, right: np.ndarray, sr: int) -> np.ndarray:
    """Per-bin inverse-noise-variance mix: whichever wall is cleaner at that time and pitch dominates."""
    sl, sr_ = stft(left, sr), stft(right, sr)
    nl = estimate_noise_psd(np.abs(sl) ** 2, sr) + 1e-20
    nr = estimate_noise_psd(np.abs(sr_) ** 2, sr) + 1e-20
    wl = np.clip(ndimage.uniform_filter1d(nr / (nl + nr), 5, axis=0), 0.08, 0.92)
    return istft(wl * sl + (1.0 - wl) * sr_, sr, len(left))

def narrow_low_side(left: np.ndarray, right: np.ndarray, sr: int, hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Remove vertical (L-R) rumble below `hz`; records carry little real stereo information there."""
    if hz <= 0:
        return left, right
    mid, side = 0.5 * (left + right), 0.5 * (left - right)
    side = signal.sosfiltfilt(signal.butter(2, hz, "highpass", fs=sr, output="sos"), side)
    return mid + side, mid - side

def norm_peak(x: np.ndarray, peak: float = 0.85) -> np.ndarray:
    """Normalise on the 99.99th percentile so one stray click cannot set the volume; soft-limit the rest."""
    ref = float(np.percentile(np.abs(x), 99.99))
    if ref <= 1e-12:
        return x
    y = x * (peak / ref)
    over = np.abs(y) > peak
    room = 0.999 - peak
    y[over] = np.sign(y[over]) * (peak + room * np.tanh((np.abs(y[over]) - peak) / room))
    return y
