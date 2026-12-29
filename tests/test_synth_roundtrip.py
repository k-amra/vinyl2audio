from __future__ import annotations

import numpy as np
from scipy import signal

from tests.synth import apply_riaa_preemphasis, make_test_signal, render_groove_strip, score_stereo_truth
from vinyl2audio.audio.filters import dsp_chain, make_riaa_sos
from vinyl2audio.tracking.dp import dp_refine
from vinyl2audio.tracking.edges import compute_rise_image, compute_sobel_x_clean


def test_synthetic_groove_roundtrip_recovers_stereo() -> None:
    fs = 94_000.0
    vel_L, vel_R, meta = make_test_signal(fs=fs, dur_s=1.0)
    pre_L = apply_riaa_preemphasis(vel_L, fs)
    pre_R = apply_riaa_preemphasis(vel_R, fs)

    sos_hp = signal.butter(3, 40.0, btype="highpass", fs=fs, output="sos")
    sos_lp = signal.butter(4, 5500.0, btype="lowpass", fs=fs, output="sos")
    riaa = make_riaa_sos(fs)

    # Remove sub-40 Hz integration drift so the groove stays inside the DP band.
    disp_L = np.cumsum(signal.sosfiltfilt(sos_hp, pre_L))
    disp_R = np.cumsum(signal.sosfiltfilt(sos_hp, pre_R))
    disp_L = signal.sosfiltfilt(sos_hp, disp_L)
    disp_R = signal.sosfiltfilt(sos_hp, disp_R)
    scale = 2.0 / max(float(np.max(np.abs(disp_L))), float(np.max(np.abs(disp_R))), 1e-12)
    disp_L *= scale
    disp_R *= scale

    img, _, _ = render_groove_strip(
        disp_L, disp_R, width=120, ridge_w=10.0, edge_blur=1.2,
        faint_left=0.35, noise_std=0.015, rng=np.random.default_rng(7),
    )
    h = img.shape[0]
    mask = np.full(img.shape, 255, dtype=np.uint8)
    gx_fall = -compute_sobel_x_clean(np.sqrt(np.maximum(img, 0.0)))
    gx_rise = compute_sobel_x_clean(compute_rise_image(img, 0.6, 1, prep="cap"))

    est_R = dp_refine(gx_fall, mask, np.full((1, h), 65.0), radius=7)[0][0]
    est_L = dp_refine(gx_rise, mask, np.full((1, h), 55.0), radius=7)[0][0]

    dec_L = dsp_chain(est_L, fs, 40.0, 5500.0, 12.0, True, decrackle_k=8.4)
    dec_R = dsp_chain(est_R, fs, 40.0, 5500.0, 12.0, True, decrackle_k=8.4)

    # Phase-matched causal RIAA references.
    ref_L = signal.sosfiltfilt(sos_lp, signal.sosfilt(riaa, signal.sosfiltfilt(sos_hp, pre_L * scale)))
    ref_R = signal.sosfiltfilt(sos_lp, signal.sosfilt(riaa, signal.sosfiltfilt(sos_hp, pre_R * scale)))

    scores = score_stereo_truth(dec_L, dec_R, ref_L, ref_R, fs, meta)
    # Exact noiseless ground truth scores ~15.7 dB vs ref due to segment-edge/filter phase;
    # with noise_std=0.015 and edge_blur=1.2, dp_refine achieves ~0.05 px RMS (~12 dB SNR).
    assert scores["snr_1k_L_db"] > 10.0, scores
    assert scores["snr_1k_R_db"] > 10.0, scores
    assert scores["crosstalk_L_into_R_db"] < -25.0, scores
    assert scores["crosstalk_R_into_L_db"] < -25.0, scores
