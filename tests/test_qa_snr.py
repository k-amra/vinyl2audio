from __future__ import annotations

import numpy as np

from vinyl2audio.qa.metrics import band_snr_db_cross, build_qa_checks


def test_cross_spectrum_snr_unbiased_at_0db_and_10db() -> None:
    rng = np.random.default_rng(123)
    fs = 48_000.0
    n = 200_000
    s = rng.normal(0.0, 1.0, n)
    n_a = rng.normal(0.0, 1.0, n)
    n_b = rng.normal(0.0, 1.0, n)

    snr_0 = band_snr_db_cross(s + n_a, s + n_b, fs, 1000.0, 4000.0)
    assert abs(snr_0 - 0.0) < 0.5, f"expected ~0 dB, got {snr_0}"

    gain_10db = np.sqrt(10.0)
    snr_10 = band_snr_db_cross(gain_10db * s + n_a, gain_10db * s + n_b, fs, 1000.0, 4000.0)
    assert abs(snr_10 - 10.0) < 0.5, f"expected ~10 dB, got {snr_10}"


def test_build_qa_checks_warns_on_bad_metrics() -> None:
    rep = {"rise_ok": False, "balance_no_declick": {"L_over_R_db": 5.2}}
    tr = {
        "repaired_pct": {"rise": 12.0, "fall": 2.0},
        "loop": {"overlap_fall_rows": 400},
        "groove_width_px": {"median": 25.0},
    }
    statuses = {c["name"]: c["status"] for c in build_qa_checks(rep, tr)}
    assert statuses["rise_ok"] == "WARN"
    assert statuses["lr_balance_db"] == "WARN"
    assert statuses["rebuilt_rise_pct"] == "WARN"
    assert statuses["rebuilt_fall_pct"] == "PASS"
    assert statuses["loop_overlap_fall_rows"] == "WARN"
    assert statuses["groove_width_px"] == "WARN"
