from __future__ import annotations

import numpy as np
from scipy import signal
from fractions import Fraction
from vinyl2audio.audio.declick import declick, decrackle


import logging

log = logging.getLogger(__name__)


RIAA_US = (3180.0, 318.0, 75.0)  # bass shelf, turnover, treble roll-off (microseconds)


def make_riaa_sos(fs: float, time_constants_us: tuple[float, float, float] = RIAA_US) -> np.ndarray:
    """Playback equaliser, 0 dB at 1 kHz. A third constant of 0 means no treble roll-off."""
    tau1, tau2, tau3 = (t / 1e6 for t in time_constants_us)
    poles = [-1.0 / tau1] + ([-1.0 / tau3] if tau3 > 0 else [])
    gain = tau2 / (tau1 * tau3) if tau3 > 0 else tau2 / tau1
    zd, pd, kd = signal.bilinear_zpk([-1.0 / tau2], poles, gain, fs)
    sos = signal.zpk2sos(zd, pd, kd)
    _, h = signal.sosfreqz(sos, worN=[1000.0], fs=fs)
    sos[0, :3] /= np.abs(h[0])
    return sos

def differentiate(x: np.ndarray) -> np.ndarray:
    """Five-point derivative: far flatter at high frequency than np.gradient."""
    v = np.gradient(x)
    if len(x) >= 5:
        v[2:-2] = (x[:-4] - 8.0 * x[1:-3] + 8.0 * x[3:-1] - x[4:]) / 12.0
    return v

def dsp_chain(
    x: np.ndarray,
    fs: float,
    hp_hz: float,
    lp_hz: float,
    declick_k: float,
    use_declick: bool,
    decrackle_k: float = 0.0,
    declick_near_k: float | None = None,
    declick_near_ms: float = 2.0,
    eq_us: tuple[float, float, float] = RIAA_US,
) -> np.ndarray:
    """x must already be in playback order: the RIAA filter is causal."""
    sos_hp = signal.butter(3, hp_hz, btype="highpass", fs=fs, output="sos")
    vel = differentiate(signal.sosfiltfilt(sos_hp, x))
    if use_declick:
        vel, pct = declick(vel, fs, declick_k, declick_near_k, declick_near_ms)
        log.info(f"    declick  : repaired {pct:.3f}% of samples")
        if decrackle_k > 0:
            vel, pct = decrackle(vel, fs, decrackle_k)
            log.info(f"    decrackle: repaired {pct:.3f}% of samples")
    vel = signal.sosfilt(make_riaa_sos(fs, eq_us), vel)
    sos_lp = signal.butter(4, min(lp_hz, fs * 0.42), btype="lowpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos_lp, vel)

def resample_exact(sig: np.ndarray, fs_in: float, fs_out: int) -> np.ndarray:
    """Band-limited polyphase resampling (ratio accurate to a few tens of ppm)."""
    ratio = Fraction(float(fs_out) / float(fs_in)).limit_denominator(4000)
    return signal.resample_poly(sig, ratio.numerator, ratio.denominator)
