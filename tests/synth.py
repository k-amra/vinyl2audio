from __future__ import annotations

import numpy as np
from scipy import signal


def riaa_pb_response(freqs: np.ndarray) -> np.ndarray:
    tau1, tau2, tau3 = 3180e-6, 318e-6, 75e-6
    s = 1j * 2.0 * np.pi * freqs
    h = (1.0 + s * tau2) / ((1.0 + s * tau1) * (1.0 + s * tau3))
    s1k = 1j * 2.0 * np.pi * 1000.0
    h1k = (1.0 + s1k * tau2) / ((1.0 + s1k * tau1) * (1.0 + s1k * tau3))
    return h / np.abs(h1k)


def apply_riaa_preemphasis(vel: np.ndarray, fs: float) -> np.ndarray:
    """Exact inverse of playback RIAA in frequency domain."""
    n = len(vel)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    h_rec = 1.0 / riaa_pb_response(freqs)
    # Soft roll above 0.44 * fs to avoid amplifying Nyquist noise
    taper = 1.0 / (1.0 + (freqs / (0.44 * fs)) ** 8)
    return np.fft.irfft(np.fft.rfft(vel) * h_rec * taper, n=n)


def make_test_signal(fs: float = 94_000.0, dur_s: float = 1.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build known stereo velocity test signal with tones, sweep, silence, and artificial clicks."""
    n = int(round(fs * dur_s))
    t = np.arange(n, dtype=np.float64) / fs
    vel_L = np.zeros(n, dtype=np.float64)
    vel_R = np.zeros(n, dtype=np.float64)
    s = n // 5
    # 0: 1 kHz mono, 1: L=700 Hz / R=1300 Hz stereo, 2: log sweep, 3: silence, 4: 1 kHz + clicks
    vel_L[:s] = vel_R[:s] = 0.5 * np.sin(2 * np.pi * 1000.0 * t[:s])
    vel_L[s : 2 * s] = 0.5 * np.sin(2 * np.pi * 700.0 * t[s : 2 * s])
    vel_R[s : 2 * s] = 0.5 * np.sin(2 * np.pi * 1300.0 * t[s : 2 * s])
    sw = signal.chirp(t[2 * s : 3 * s] - t[2 * s], f0=100.0, t1=dur_s / 5.0, f1=6000.0, method="logarithmic")
    vel_L[2 * s : 3 * s] = vel_R[2 * s : 3 * s] = 0.4 * sw
    vel_L[4 * s :] = vel_R[4 * s :] = 0.5 * np.sin(2 * np.pi * 1000.0 * t[4 * s :])
    clicks = [4 * s + int(0.04 * fs), 4 * s + int(0.11 * fs)]
    for ci in clicks:
        if ci < n:
            vel_L[ci] += 3.0
            vel_R[ci] += 3.0
    return vel_L, vel_R, {"seg": s, "clicks": clicks}


def render_groove_strip(
    disp_L: np.ndarray,
    disp_R: np.ndarray,
    width: int = 120,
    ridge_w: float = 10.0,
    edge_blur: float = 1.2,
    faint_left: float = 0.35,
    noise_std: float = 0.02,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Render a single vertical groove strip with inner (L) rising edge and outer (R) falling edge.
    Returns (image_float32, true_L_x, true_R_x).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    h = len(disp_L)
    x = np.arange(width, dtype=np.float64)[None, :]
    cx = width * 0.5
    true_L = cx - 0.5 * ridge_w + disp_L
    true_R = cx + 0.5 * ridge_w + disp_R
    # Smooth rising edge (scaled by faint_left) and crisp falling edge
    rise = 0.5 * (1.0 + np.tanh((x - true_L[:, None]) / edge_blur))
    fall = 0.5 * (1.0 - np.tanh((x - true_R[:, None]) / edge_blur))
    img = (faint_left * rise + (1.0 - faint_left) * 0.5) * fall
    img = img + rng.normal(0.0, noise_std, size=img.shape)
    return np.clip(img, 0.0, 2.0).astype(np.float32), true_L, true_R


def score_stereo_truth(dec_L: np.ndarray, dec_R: np.ndarray, ref_L: np.ndarray, ref_R: np.ndarray, fs: float, meta: dict) -> dict:
    """Compute SNR, crosstalk (dB), and silence floor on the 5-segment test signal."""
    s = meta["seg"]
    # Mono 1 kHz SNR (seg 0)
    def _snr(x, r):
        x0 = x - np.mean(x)
        r0 = r - np.mean(r)
        g = float(np.dot(x0, r0) / (np.dot(r0, r0) + 1e-18))
        err = x0 - g * r0
        return float(10.0 * np.log10((np.mean((g * r0) ** 2) + 1e-18) / (np.mean(err**2) + 1e-18)))

    # Crosstalk on seg 1 (L=700 Hz, R=1300 Hz)
    def _tone_amp(sig, freq):
        t = np.arange(len(sig)) / fs
        return float(np.abs(np.mean(sig * np.exp(-1j * 2 * np.pi * freq * t))))

    sl = dec_L[s : 2 * s]
    sr = dec_R[s : 2 * s]
    xt_l2r = 20.0 * np.log10((_tone_amp(sr, 700.0) + 1e-12) / (_tone_amp(sl, 700.0) + 1e-12))
    xt_r2l = 20.0 * np.log10((_tone_amp(sl, 1300.0) + 1e-12) / (_tone_amp(sr, 1300.0) + 1e-12))
    return {
        "snr_1k_L_db": round(_snr(dec_L[:s], ref_L[:s]), 2),
        "snr_1k_R_db": round(_snr(dec_R[:s], ref_R[:s]), 2),
        "crosstalk_L_into_R_db": round(float(xt_l2r), 2),
        "crosstalk_R_into_L_db": round(float(xt_r2l), 2),
        "silence_rms_L": round(float(np.std(dec_L[3 * s : 4 * s])), 5),
        "silence_rms_R": round(float(np.std(dec_R[3 * s : 4 * s])), 5),
    }
