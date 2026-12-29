from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests.synth import riaa_pb_response
from vinyl2audio.audio.declick import declick
from vinyl2audio.audio.filters import make_riaa_sos
from vinyl2audio.audio.splice import splice_full_spiral
from vinyl2audio.dsp_utils import find_subpixel_lag
from vinyl2audio.tracking import constants as _C
from vinyl2audio.tracking.edges import compute_sobel_x_clean, track_fixed_noncrossing
from vinyl2audio.tracking.loop import fit_loop_geometry
from vinyl2audio.tracking.offpicture import off_picture
from vinyl2audio.tracking.seeds import check_seam_groove_shift, estimate_seam_shifts, seeds_from_matrix


def test_riaa_magnitude_and_forward_causality() -> None:
    fs = 95_551.0
    sos = make_riaa_sos(fs)
    # Within 0.1 dB across the audio band below bilinear Nyquist roll-off
    freqs = np.array([20.0, 50.0, 100.0, 300.0, 500.0, 1000.0, 2122.0, 4000.0, 5000.0])
    _, h_dig = signal.sosfreqz(sos, worN=freqs, fs=fs)
    h_ref = riaa_pb_response(freqs)
    err_db = np.abs(20.0 * np.log10(np.abs(h_dig) / np.abs(h_ref)))
    assert float(np.max(err_db)) < 0.1, f"RIAA error too large: {err_db}"

    # Strict causality: zero energy before impulse (no pre-echo)
    imp = np.zeros(4096, dtype=np.float64)
    imp[1000] = 1.0
    y = signal.sosfilt(sos, imp)
    pre_energy = float(np.sum(y[:1000] ** 2))
    assert pre_energy == 0.0, f"RIAA leaked pre-echo energy: {pre_energy}"


def test_find_subpixel_lag_sign() -> None:
    t = np.linspace(0, 1, 2000)
    a = np.sin(2 * np.pi * 12 * t) + 0.5 * np.sin(2 * np.pi * 29 * t)
    for true_lag in (-5.3, -1.2, 0.0, 2.7, 6.4):
        idx = np.arange(len(a), dtype=np.float64)
        b = np.interp(idx + true_lag, idx, a)  # a[y] matches b[y - true_lag]
        est = find_subpixel_lag(a, b, max_lag=12)
        assert abs(est - true_lag) < 0.08, f"expected {true_lag}, got {est}"


def test_splice_stays_aligned_for_overlaps() -> None:
    rev_len = 20_000
    n_turns = 5
    fs = 20_000.0
    total = n_turns * rev_len + 10_000
    # Continuous known tone spanning all turns
    t = np.arange(total, dtype=np.float64) / fs
    full_tone = np.sin(2 * np.pi * 123.45 * t)
    for overlap in (800, 2000, 4000, 8000):
        row_len = rev_len + overlap
        mat = np.full((n_turns, row_len), np.nan, dtype=np.float64)
        for k in range(n_turns):
            mat[k] = full_tone[k * rev_len : k * rev_len + row_len]
        ov_mid = rev_len + overlap // 2
        spliced, used = splice_full_spiral(mat, rev_len, dk=+1, a_lag=0.0, b_lag=0.0, ov_mid_abs=ov_mid, fs_native=fs)
        assert len(used) == n_turns
        n = min(len(spliced), len(full_tone))
        corr = float(np.corrcoef(spliced[:n], full_tone[:n])[0, 1])
        assert corr > 0.9999, f"overlap={overlap} lost alignment: corr={corr}"


def test_declick_leaves_clean_tones_untouched() -> None:
    fs = 94_000.0
    t = np.arange(int(fs * 0.5)) / fs
    for freq in (300.0, 1000.0, 3000.0, 6000.0):
        tone = np.sin(2 * np.pi * freq * t)
        out, pct = declick(tone, fs, k=8.0)
        assert pct == 0.0, f"declick altered {pct:.3f}% of clean {freq} Hz tone"
        assert np.allclose(out, tone)


def test_splice_phase_exact_near_start() -> None:
    rev_len = 20_000
    n_turns = 3
    fs = 94_000.0  # fade // 2 = 117 samples
    total = n_turns * rev_len + 1000
    t = np.arange(total, dtype=np.float64) / fs
    full_tone = np.sin(2 * np.pi * 1000.0 * t)
    row_len = rev_len + 200
    mat = np.full((n_turns, row_len), np.nan, dtype=np.float64)
    for k in range(n_turns):
        mat[k] = full_tone[k * rev_len : k * rev_len + row_len]
    # Place ov_mid_abs only 40 samples past rev_len (< fade // 2 = 117)
    spliced, used = splice_full_spiral(
        mat, rev_len, dk=+1, a_lag=0.0, b_lag=0.0, ov_mid_abs=rev_len + 40, fs_native=fs
    )
    assert len(used) == n_turns
    n = min(len(spliced), len(full_tone))
    assert float(np.corrcoef(spliced[:n], full_tone[:n])[0, 1]) > 0.9999


def test_splice_raises_on_dropped_turn() -> None:
    rev_len = 20_000
    mat = np.ones((3, rev_len + 2000), dtype=np.float64)
    mat[1, :] = np.nan  # missing interior turn
    with pytest.raises(RuntimeError):
        splice_full_spiral(
            mat, rev_len, dk=+1, a_lag=0.0, b_lag=0.0, ov_mid_abs=rev_len + 1000, fs_native=20_000.0
        )


def test_estimate_seam_shifts_subpixel_d7() -> None:
    n_cols = 4000
    h = 2000
    ys = np.arange(n_cols, dtype=np.float64)
    base = 100.0 + 3.0 * np.sin(2 * np.pi * ys / 250.0) + 1.5 * np.sin(2 * np.pi * ys / 113.0)
    k = 12
    mat = np.vstack([base + i * 25.0 for i in range(k)])

    true_tx = 2.35
    true_ty = 500.42
    y_src = np.arange(h, dtype=np.float64)
    local_mat = np.vstack([
        np.interp(y_src + true_ty, ys, base) + i * 25.0 - true_tx for i in range(k)
    ])

    # Choose fractional initial ty_eff that would bias round(ty_eff) by ~0.4 px
    for ty_eff in (500.0, 501.6):
        dxs, lags = estimate_seam_shifts(mat, local_mat, tx_eff=0.0, ty_eff=ty_eff)
        assert abs(float(np.median(dxs)) - true_tx) < 0.05
        assert abs(float(np.median(lags)) - (true_ty - ty_eff)) < 0.05


def test_declick_endpoint_safe_and_reduces_clicks() -> None:
    fs = 94_000.0
    t = np.arange(int(fs * 0.4)) / fs
    clean = 0.5 * np.sin(2 * np.pi * 1000.0 * t)
    dirty = clean.copy()
    dirty[0] += 5.0
    dirty[-1] -= 5.0
    dirty[10_000] += 5.0
    dirty[25_000] -= 5.0
    out, pct = declick(dirty, fs, k=8.0)
    assert pct > 0.0
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) < 6.0
    err_before = float(np.mean((dirty[1:-1] - clean[1:-1]) ** 2))
    err_after = float(np.mean((out[1:-1] - clean[1:-1]) ** 2))
    assert 10.0 * np.log10(err_before / max(err_after, 1e-18)) > 15.0


def test_track_fixed_noncrossing_capped_rise() -> None:
    rng = np.random.default_rng(7)
    h, w = 2000, 120
    t = np.arange(h) / 94_000.0
    disp_L = 1.5 * np.sin(2 * np.pi * 200.0 * t)
    disp_R = 1.5 * np.sin(2 * np.pi * 350.0 * t)
    x = np.arange(w, dtype=np.float64)[None, :]
    cx = w * 0.5
    true_L = cx - 5.5 + disp_L
    true_R = cx + 5.5 + disp_R

    # Land=0.15, shelf (true_L .. true_L+4)=0.65, bright inner step=1.40 -> uncapped step wins
    rise_outer = 0.5 * (1.0 + np.tanh((x - true_L[:, None]) / 0.8))
    rise_inner = 0.5 * (1.0 + np.tanh((x - (true_L[:, None] + 4.0)) / 0.8))
    fall_outer = 0.5 * (1.0 - np.tanh((x - true_R[:, None]) / 0.8))
    img = (0.15 + 0.50 * rise_outer + 0.75 * rise_inner) * fall_outer
    img = np.clip(img + rng.normal(0.0, 0.015, size=img.shape), 0.0, 2.5).astype(np.float32)

    mask = np.full(img.shape, 255, dtype=np.uint8)
    gx_neg = -compute_sobel_x_clean(img)
    gx_rise = compute_sobel_x_clean(np.minimum(img, _C.RISE_CAP))

    loc_f = track_fixed_noncrossing(gx_neg, mask, np.array([true_R[h // 2]]), h // 2, search_r=10)
    loc_r, stats = track_fixed_noncrossing(
        gx_rise, mask, np.array([true_R[h // 2] - _C.WALL_WIDTH]), h // 2,
        search_r=_C.RISE_SNAP_R, track_r=_C.RISE_TRACK_R, return_stats=True,
    )
    assert float(np.median(np.abs(loc_f[0] - true_R))) < 0.6
    assert float(np.median(np.abs(loc_r[0] - true_L))) < 0.6
    assert stats["edge_hit_pct"] < 1.0


def test_ema_tracker_tight_window_and_min_sep() -> None:
    h, w = 800, 1000
    y = np.arange(h, dtype=np.float64)
    # Loud 45 RPM modulation (peak slope ~0.45 px/row) with an adjacent groove 24 px away
    # and a bright distractor spike jumping toward the neighbor.
    true_x0 = 400.0 + 4.0 * np.sin(2 * np.pi * y / 56.0)
    true_x1 = 424.0 + 4.0 * np.sin(2 * np.pi * y / 56.0 + 0.5)
    x = np.arange(w, dtype=np.float64)[None, :]
    img = (
        np.exp(-0.5 * ((x - true_x0[:, None]) / 1.4) ** 2)
        + np.exp(-0.5 * ((x - true_x1[:, None]) / 1.4) ** 2)
    ).astype(np.float32)
    # Add a strong glint 7 px to the right of groove 0 (would hijack a wide window)
    img[:, 410] += 3.0
    mask = np.full(img.shape, 255, dtype=np.uint8)
    loc = track_fixed_noncrossing(
        img, mask, np.array([true_x0[h // 2], true_x1[h // 2]]), h // 2,
        search_r=6, track_r=2, pred_alpha=0.35,
    )
    assert float(np.median(np.abs(loc[0] - true_x0))) < 0.8
    assert float(np.median(np.abs(loc[1] - true_x1))) < 0.8
    assert float(np.min(loc[1] - loc[0])) >= 2 * _C.DEFAULT_HALF_SEP - 1.0


def test_seeds_from_matrix_unclipped_and_raises_on_empty() -> None:
    mat = np.full((5, 100), np.nan, dtype=np.float64)
    with pytest.raises(RuntimeError):
        seeds_from_matrix(mat, 50, tx_eff=0.0, w=200, median_pitch=30.0)
    mat[:, 40:61] = np.array([-10.0, 20.0, 50.0, 80.0, 210.0])[:, None]
    unclipped = seeds_from_matrix(mat, 50, tx_eff=0.0, w=200, median_pitch=30.0, clip=False)
    assert unclipped[0] == -10.0 and unclipped[-1] == 210.0


def test_check_seam_groove_shift_detects_plus_minus_one() -> None:
    k, n_cols, h = 25, 1200, 800
    pitch = 30.0
    rng = np.random.default_rng(42)
    ys = np.arange(n_cols, dtype=np.float64)
    # Give each groove distinct modulation (like adjacent vinyl turns).
    mat_f = np.vstack([
        100.0 + i * pitch + 2.5 * np.sin(2 * np.pi * ys / (130.0 + 17.0 * i) + rng.uniform(0, 6.28))
        + 1.8 * np.sin(2 * np.pi * ys / (61.0 + 7.0 * i) + rng.uniform(0, 6.28))
        for i in range(k)
    ])
    # True tx_eff=0, wrong tx_eff=+22 causes seed=mat[i]-22 to snap onto groove i-1 at mat[i-1]
    wrong_tx = 22.0
    loc_f = np.full((k, h), np.nan, dtype=np.float64)
    for i in range(1, k):
        loc_f[i] = mat_f[i - 1, :h]
    dk_err, dx_fix = check_seam_groove_shift(mat_f, loc_f, tx_eff=wrong_tx, ty_eff=0.0, median_pitch=pitch)
    assert dk_err == 1
    assert abs(dx_fix - (-wrong_tx)) < 0.2


def test_fit_loop_geometry_rejects_dk0_and_bad_vtx() -> None:
    k, rev_len, ov = 24, 2000, 1200
    pitch = 30.0
    ys = np.arange(rev_len + ov, dtype=np.float64)
    # Periodic across grooves so dk=+1 and dk=+2 both have high NCC; v_tx selects dk=+1.
    mod = 2.0 * np.sin(2 * np.pi * ys / 210.0) + 1.2 * np.sin(2 * np.pi * ys / 97.0)
    mat = np.full((k, rev_len + ov), np.nan, dtype=np.float64)
    for i in range(k):
        mat[i] = 100.0 + i * pitch + np.interp(ys + i * rev_len, np.arange(rev_len * k + ov), np.tile(mod, k + 1)[: rev_len * k + ov])
    # Make true v_tx = 0.0 (mat[i, rev_len:] == mat[i+1, :ov] with shift 0)
    dk, _, _, _ = fit_loop_geometry(mat, rev_len, v_tx=0.0, median_pitch=pitch)
    assert dk == 1


def test_off_picture_checks_only_rows_near_edge() -> None:
    # Flaw: a groove that only comes near the right edge in a slanted corner was
    # checked (and could be discarded) along its whole length. A weak step far
    # from the edge must not discard it; a weak step where it IS near the edge must.
    h, w, pitch = 2400, 400, 25.0
    rest_x, target_x = 100.0, 300.0

    def build(corner_only: bool, weak: slice):
        rot = np.zeros((h, w), dtype=np.float32)
        rot[:, 85:102] = 1.0  # rest groove: strong step everywhere, sets `typical`
        strong = np.ones(h, dtype=bool)
        strong[weak] = False
        rot[strong, 285:302] = 1.0  # target groove: bright inside, dark outside
        mask = np.full((h, w), 255, dtype=np.uint8)
        if corner_only:
            mask[2000:, 321:] = 0  # right edge slants in only in the corner rows
        else:
            mask[:, 321:] = 0
        fall = np.vstack([np.full(h, rest_x), np.full(h, target_x)])
        return rot, mask, fall

    # Near the edge only in rows >=2000 (strong there); weak far from the edge.
    rot, mask, fall = build(corner_only=True, weak=slice(400, 1200))
    gone = off_picture(rot, mask, fall, pitch)
    assert not gone[1, 500:1100].any(), "weak step far from the edge discarded the groove"

    # Near the edge on every row; the same weak stretch is now at the edge.
    rot, mask, fall = build(corner_only=False, weak=slice(800, 1600))
    gone = off_picture(rot, mask, fall, pitch)
    assert gone[1, 1000:1400].all(), "weak step at the edge was not discarded"


def test_splice_skips_incomplete_edge_turn() -> None:
    rev_len = 2000
    mat = np.full((4, rev_len + 600), 10.0, dtype=np.float64)
    mat[0, 500:1000] = np.nan  # 500-row interior gap on first edge turn
    spliced, used = splice_full_spiral(
        mat, rev_len, dk=+1, a_lag=0.0, b_lag=0.0, ov_mid_abs=rev_len + 300, fs_native=20_000.0
    )
    assert used == [1, 2, 3]
    assert len(spliced) > rev_len



