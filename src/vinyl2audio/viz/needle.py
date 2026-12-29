"""Where on the disc each moment of a layer's audio comes from.

The result is in the same polar coordinates as the disc renderer (viz/disc.py):
radius in full-resolution px from the record centre, and ``turn`` in [0, 1),
clockwise on screen from 3 o'clock.
"""
from __future__ import annotations

import numpy as np

from vinyl2audio.audio.splice import splice_full_spiral
from vinyl2audio.io import load_json
from vinyl2audio.settings import Project
from vinyl2audio.viz.disc import apply_tracking_shifts


def _placed_radius(layer: str, reg: dict) -> tuple[float, float]:
    """(median frame shift, radial drift per row) exactly as the disc renderer applies them."""
    closed, _ = apply_tracking_shifts(layer, reg, close_loop_tx=True)
    raw, _ = apply_tracking_shifts(layer, reg, close_loop_tx=False)
    slopes = [(a["tx"] - b["tx"]) / a["ty"] for a, b in zip(raw["frames"], closed["frames"]) if abs(a["ty"]) > 1]
    tx_ref = float(np.median([f["tx"] for f in closed["frames"]]))
    return tx_ref, float(np.median(slopes)) if slopes else 0.0


def layer_track(project: Project, layer: str, wav_seconds: float) -> dict | None:
    """Needle samples, one per revolution, timed to the layer's WAV. None if unavailable.

    The pipeline module must already point at ``project`` (pipeline.apply_project).
    """
    cache = project.cache_dir / layer
    reg_path, npz_path = cache / "registration_global.json", cache / "full_matrix.npz"
    if not reg_path.is_file() or not npz_path.is_file() or wav_seconds <= 0:
        return None
    reg = load_json(reg_path)
    if "r_min" not in reg:
        return None
    reg["_reg_path_name"] = reg_path.name

    with np.load(npz_path) as d:
        fall, rise = d["mat_fall"].astype(np.float64), d["mat_rise"].astype(np.float64)
        rev_len = int(d["rev_len"][0])
        if "rise_ok" not in d or bool(d["rise_ok"][0]):
            fall = np.where(np.isfinite(rise), fall, np.nan)
        dk, ov_mid = int(d["dk_f"][0]), int(d["ov_mid_f"][0])
        a_lag, b_lag = float(d["a_f"][0]), float(d["b_f"][0])

    fs_native = rev_len / (60.0 / project.rpm)
    signal_, used = splice_full_spiral(fall, rev_len, dk, a_lag, b_lag, ov_mid, fs_native)
    n = len(signal_)
    if n < 2 or not used:
        return None

    # turn i of the splice ends at sample ends[i], which is matrix row ov_mid
    # (dk == 0 means no splicing: the signal is one matrix row from its first column)
    first_row = int(np.flatnonzero(np.isfinite(fall[used[0]]))[0]) if dk else 0
    if len(used) == 1:
        ends = np.array([float(ov_mid - first_row)])
    else:
        ends = np.cumsum([float(ov_mid - first_row)] + [rev_len + a_lag + b_lag * g for g in used[:-1]])

    tx_ref, drift = _placed_radius(layer, reg)
    duration = n / fs_native
    period = 60.0 / project.rpm
    stretch = wav_seconds / duration
    times = np.append(np.arange(0.0, duration, period), duration)
    radii, turns = [], []
    for t in times:
        m = min(n - 1.0, t * fs_native)
        if project.audio.reverse:
            m = n - 1.0 - m
        i = min(int(np.searchsorted(ends, m, side="right")), len(used) - 1)
        row = ov_mid - (ends[i] - m)
        wall = fall[used[i]]
        col = int(np.clip(round(row), 0, len(wall) - 1))
        near = wall[max(0, col - 500): col + 500]
        if not np.isfinite(near).any():
            finite = np.flatnonzero(np.isfinite(wall))
            near = wall[[finite[np.argmin(np.abs(finite - col))]]]
        radii.append(float(reg["r_min"]) + float(np.nanmedian(near)) - drift * row - tx_ref)
        turns.append((row % rev_len) / rev_len)
    return {
        "t": [round(float(t * stretch), 4) for t in times],
        "r": [round(r, 1) for r in radii],
        "turn": [round(float(v), 5) for v in turns],
        "period": period * stretch,
        "dir": -1 if project.audio.reverse else 1,
    }
