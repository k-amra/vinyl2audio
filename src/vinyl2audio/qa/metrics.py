from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
from scipy import signal

from vinyl2audio import legacy_config as config
from vinyl2audio.imaging.unwrap import unwrap_frame
from vinyl2audio.io import PipelineError, load_json, load_registration_global, save_json
from vinyl2audio.tracking import constants as _C
from vinyl2audio.tracking.run import frame_gradients, track_fall
from vinyl2audio.tracking.seeds import detect_music_grooves_frame0
from vinyl2audio.tracking.shape import match_shape
from vinyl2audio.audio.splice import splice_full_spiral
from vinyl2audio.audio.filters import differentiate, dsp_chain
from vinyl2audio.audio.declick import declick
from vinyl2audio.settings import Project, default_project_path, load_project, resolve_npy_path
from vinyl2audio.dsp_utils import find_subpixel_lag_and_corr

_PROJECT: Project | None = None


import logging

log = logging.getLogger(__name__)


def _resolve_npy(raw: str) -> Path:
    return resolve_npy_path(raw, _PROJECT) if _PROJECT is not None else Path(raw)


def band_snr_db_cross(a: np.ndarray, b: np.ndarray, fs: float, lo: float, hi: float) -> float:
    """Unbiased single-view SNR (dB) from real cross-spectrum: r = Re(P_ab) / sqrt(P_aa * P_bb)."""
    nperseg = min(4096, max(256, len(a) // 2))
    f, paa = signal.welch(a, fs=fs, nperseg=nperseg)
    _, pbb = signal.welch(b, fs=fs, nperseg=nperseg)
    _, pab = signal.csd(a, b, fs=fs, nperseg=nperseg)
    m = (f >= lo) & (f <= hi)
    if not np.any(m):
        return float("nan")
    denom = np.sqrt(np.maximum(paa[m] * pbb[m], 1e-30))
    rm = float(np.mean(np.real(pab[m]) / denom))
    if rm <= 0.0:
        return -20.0
    rc = float(np.clip(rm, 1e-3, 1.0 - 1e-4))
    return float(10.0 * np.log10(rc / (1.0 - rc)))


def measure_frame_rate_tones(audio: np.ndarray, fs: float, n_frames: int, rpm: float) -> dict:
    f_fund = n_frames / (60.0 / rpm)  # 32.25 Hz outer, 28.5 Hz middle @ 45 RPM
    seg = audio[: min(len(audio), int(fs * 60))]
    if len(seg) < 1024:
        return {"fundamental_hz": float(f_fund), "db_above_local_floor": {}}
    nperseg = min(len(seg), int(fs * 4))  # 0.25 Hz resolution
    freqs, psd = signal.welch(seg, fs=fs, nperseg=nperseg)
    psd_db = 10.0 * np.log10(np.maximum(psd, 1e-20))
    harmonics = {}
    for h in range(1, 9):
        fh = f_fund * h
        if fh >= fs * 0.45:
            break
        peak_m = np.abs(freqs - fh) <= 0.6
        base_m = (np.abs(freqs - fh) >= 1.5) & (np.abs(freqs - fh) <= 6.0)
        if np.any(peak_m) and np.any(base_m):
            harmonics[f"{h}x_{fh:.2f}Hz"] = round(float(np.max(psd_db[peak_m]) - np.median(psd_db[base_m])), 2)
    return {"fundamental_hz": float(f_fund), "db_above_local_floor": harmonics}


def measure_repeatability(
    layer: str,
    pair_idx: int,
    fs_native: float,
    *,
    fall_prep: str = "sqrt",
    dp_radius: int = 7,
    pred_alpha: float = 0.20,
    use_shape: bool = True,
    shape_weight: float = _C.SHAPE_WEIGHT,
    shape_half_widths: tuple[int, ...] = _C.SHAPE_HALF_WIDTHS,
    project: Project | None = None,
) -> dict:
    hint = str(project.root / "project.toml") if project is not None else ""
    _, reg = load_registration_global(config.CACHE_DIR / layer, hint)
    frames = reg["frames"]
    fa, fb = frames[pair_idx], frames[pair_idx + 1]
    pitch = float(reg["median_pitch_px"])
    search_r = max(10, min(14, int(round(pitch * config.SEARCH_RADIUS_FRAC))))

    raw_a = np.load(resolve_npy_path(fa["npy"], project) if project else _resolve_npy(fa["npy"])).astype(np.float32)
    raw_b = np.load(resolve_npy_path(fb["npy"], project) if project else _resolve_npy(fb["npy"])).astype(np.float32)
    ra, ma = unwrap_frame(raw_a, fa)
    rb, mb = unwrap_frame(raw_b, fb)
    gx_neg_a, _, ga = frame_gradients(ra, _C.RISE_CAP, _C.CLOSE_W, "cap", fall_prep)
    gx_neg_b, _, gb = frame_gradients(rb, _C.RISE_CAP, _C.CLOSE_W, "cap", fall_prep)

    seeds = detect_music_grooves_frame0(gx_neg_a, ma, pitch)
    la = track_fall(
        ga, gx_neg_a, ma, seeds, ra.shape[0] // 2, seeds,
        search_r=search_r, pred_alpha=pred_alpha, refine_r_fall=0, dp_radius=dp_radius,
    )[0]
    ty_rel = float(fb["ty"] - fa["ty"])
    tx_rel = float(fb["tx"] - fa["tx"])

    ov0 = max(0, int(np.ceil(ty_rel + 200)))
    ov1 = min(ra.shape[0], int(np.floor(ty_rel + rb.shape[0] - 200)))
    if ov1 - ov0 < 600:
        return {"error": f"overlap too small ({ov1 - ov0} px)"}
    ym_a = (ov0 + ov1) // 2
    y_seed_b = int(round(ym_a - ty_rel))

    # Drop any groove that is NaN at ym_a before calling track_fall
    ok_seed = np.isfinite(la[:, ym_a])
    if ok_seed.sum() < 5:
        return {"error": f"too few finite seeds at overlap midpoint ({int(ok_seed.sum())})"}
    la_ok = la[ok_seed]
    seeds_b = np.clip(la_ok[:, ym_a] - tx_rel, 2.0, rb.shape[1] - 3.0)
    lb = track_fall(
        gb, gx_neg_b, mb, seeds_b, y_seed_b, seeds_b,
        search_r=search_r, pred_alpha=pred_alpha, refine_r_fall=0, dp_radius=dp_radius,
    )[0]
    if use_shape:
        la_ok = (1.0 - shape_weight) * la_ok + shape_weight * match_shape(
            ra, ma, la_ok, shape_half_widths=shape_half_widths)
        lb = (1.0 - shape_weight) * lb + shape_weight * match_shape(
            rb, mb, lb, shape_half_widths=shape_half_widths)

    y_grid = np.arange(ov0, ov1, dtype=np.float64)
    y_src = np.arange(rb.shape[0], dtype=np.float64)
    dxs, lags = [], []
    as_list, bs_list = [], []
    for i in range(len(seeds_b)):
        a_s = la_ok[i, ov0:ov1]
        b_s = np.interp(y_grid - ty_rel, y_src, lb[i] + tx_rel, left=np.nan, right=np.nan)
        m = np.isfinite(a_s) & np.isfinite(b_s)
        if m.sum() < 800:
            continue
        dx_i = float(np.median(a_s[m] - b_s[m]))
        lag_i, ncc_i = find_subpixel_lag_and_corr(a_s, b_s, max_lag=16)
        if ncc_i < 0.05 and abs(lag_i) >= 15.5:
            continue
        dxs.append(dx_i)
        lags.append(lag_i)
        # Per-groove aligned comparison removes lens/tilt lag variation across X.
        # Only differentiate contiguous finite runs (never interpolated NaN gaps).
        b_al = np.interp(y_grid - ty_rel - lag_i, y_src, lb[i] + tx_rel + dx_i, left=np.nan, right=np.nan)
        m2 = np.isfinite(a_s) & np.isfinite(b_al)
        edges = np.flatnonzero(np.diff(m2.astype(np.int8), prepend=0, append=0))
        for s_idx, e_idx in zip(edges[::2], edges[1::2]):
            if e_idx - s_idx >= 800:
                av = differentiate(a_s[s_idx:e_idx])[100:-100]
                bv = differentiate(b_al[s_idx:e_idx])[100:-100]
                as_list.append(av)
                bs_list.append(bv)

    if not as_list:
        return {"error": "no contiguous overlapping groove segments >= 800 rows"}

    a_cat = np.concatenate(as_list)
    b_cat = np.concatenate(bs_list)
    diff_cat = a_cat - b_cat
    fc, coh = signal.coherence(a_cat, b_cat, fs=fs_native, nperseg=min(4096, max(256, len(a_cat) // 2)))
    bands = [(100, 1000), (1000, 3000), (3000, 5000), (5000, 8000), (8000, 12000), (12000, 18000)]
    return {
        "pair": f"{fa['name']} vs {fb['name']}",
        "n_grooves_compared": len(dxs),
        "overlap_rows": int(ov1 - ov0),
        "dx_median_px": round(float(np.median(dxs)), 3),
        "dx_spread_px": round(float(np.std(dxs)), 3),
        "dy_lag_median_px": round(float(np.median(lags)), 3),
        "dy_lag_spread_px": round(float(np.std(lags)), 3),
        "dy_lag_min_max_px": [round(float(np.min(lags)), 2), round(float(np.max(lags)), 2)],
        "vel_diff_rms_px": round(float(np.std(diff_cat)), 5),
        "cross_frame_coherence": {f"{lo}-{hi}Hz": round(float(np.mean(coh[(fc >= lo) & (fc <= hi)])), 3) for lo, hi in bands},
        "single_view_snr_db": {f"{lo}-{hi}Hz": round(band_snr_db_cross(a_cat, b_cat, fs_native, lo, hi), 2) for lo, hi in bands},
    }


def build_qa_checks(report: dict, tr: dict | None = None) -> list[dict]:
    """Return structured pass/warn checks for one layer."""
    checks: list[dict] = []

    def _add(name: str, value, status: str, detail: str) -> None:
        checks.append({"name": name, "value": value, "status": status, "detail": detail})

    rise_ok = bool(report.get("rise_ok"))
    _add("rise_ok", rise_ok, "PASS" if rise_ok else "WARN",
         "stereo walls locked" if rise_ok else "rising wall failed validation (mono only)")

    bal = report.get("balance_no_declick")
    if bal is not None:
        db = abs(float(bal["L_over_R_db"]))
        _add("lr_balance_db", bal["L_over_R_db"], "PASS" if db <= 3.0 else "WARN", "expect |L/R| <= 3 dB")

    if tr is not None:
        rep_pct = tr.get("repaired_pct") or {}
        for side in ("rise", "fall"):
            if side in rep_pct:
                v = float(rep_pct[side])
                _add(f"rebuilt_{side}_pct", v, "PASS" if v <= 8.0 else "WARN", "expect <= 8%")
        loop = tr.get("loop") or {}
        ov_f = int(loop.get("overlap_fall_rows", 0))
        _add("loop_overlap_fall_rows", ov_f, "PASS" if ov_f >= 1500 else "WARN", "expect >= 1500 rows")
        w_med = (tr.get("groove_width_px") or {}).get("median")
        if w_med is not None:
            ok_w = 8.0 <= float(w_med) <= 18.0
            _add("groove_width_px", w_med, "PASS" if ok_w else "WARN", "expect 8..18 px")
    return checks


def _use_project(project: Project) -> None:
    """Point this module (and the legacy config it reads) at a project."""
    global _PROJECT
    _PROJECT = project
    config.RAW_DIR, config.CACHE_DIR, config.DEBUG_DIR, config.OUT_DIR = (
        project.raw_dir, project.cache_dir, project.debug_dir, project.out_dir)
    config.RPM = project.rpm
    config.OUTPUT_SR = project.output_sr
    config.HIGHPASS_HZ = project.audio.highpass_hz
    config.LOWPASS_HZ = project.audio.lowpass_hz
    config.DECLICK_K = project.audio.declick_k
    config.SEARCH_RADIUS_FRAC = project.tracking.search_radius_frac
    config.MIN_PEAK_DIST_FRAC = project.tracking.min_peak_dist_frac


# metrics are recomputed when one of these, the stage outputs or the settings change
_FINGERPRINT_CODE = (
    "qa/metrics.py", "audio/splice.py", "audio/filters.py", "audio/declick.py",
    "tracking/run.py", "tracking/shape.py", "tracking/dp.py", "tracking/_dp_viterbi.c",
    "tracking/edges.py", "tracking/seeds.py", "imaging/unwrap.py", "dsp_utils.py",
)


def _fingerprint(project: Project, layer: str, repeat_pair: int = 5) -> str:
    h = hashlib.sha256()
    cache = project.cache_dir / layer
    package = Path(__file__).resolve().parents[1]
    paths = [cache / n for n in ("full_matrix.npz", "registration_global.json", "tracking_report.json")]
    for path in paths + [package / rel for rel in _FINGERPRINT_CODE]:
        h.update(path.name.encode() + b"\0")
        if path.is_file():
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
    settings = [project.rpm, asdict(project.audio), asdict(project.tracking), repeat_pair]
    h.update(json.dumps(settings, sort_keys=True, default=str).encode())
    return h.hexdigest()


def load_or_compute_metrics(project: Project, layer: str) -> dict:
    """Metrics for the layer's current results; reuses debug/{layer}_metrics.json only if it matches them."""
    path = project.debug_dir / f"{layer}_metrics.json"
    if path.is_file():
        try:
            old = load_json(path)
        except ValueError:
            old = {}
        if old.get("fingerprint") == _fingerprint(project, layer):
            return old
    _use_project(project)
    log.info(f"Measuring quality of layer '{layer}' (saved to {path.name} for next time)...")
    return compute_metrics(layer)


def compute_metrics(layer: str, repeat_pair: int = 5) -> dict:
    """Measure the tracked result of one layer and save debug/{layer}_metrics.json."""
    layer_cache = config.CACHE_DIR / layer
    hint = str(_PROJECT.root / "project.toml") if _PROJECT is not None else ""
    reg_path, reg = load_registration_global(layer_cache, hint)
    npz_path = layer_cache / "full_matrix.npz"
    if not npz_path.is_file():
        raise PipelineError(f"Missing {npz_path}; run `vinyl2audio track {hint or '<project.toml>'} --layer {layer}` first.")
    d = np.load(npz_path)
    rev_len = int(d["rev_len"][0])
    rise_ok = bool(d["rise_ok"][0]) if "rise_ok" in d else True
    fs_native = rev_len / (60.0 / config.RPM)

    mat_fall = d["mat_fall"].astype(np.float64)
    mat_rise = d["mat_rise"].astype(np.float64)
    if rise_ok:
        both = np.isfinite(mat_rise) & np.isfinite(mat_fall)
        mat_rise = np.where(both, mat_rise, np.nan)
        mat_fall = np.where(both, mat_fall, np.nan)

    dk = int(d["dk_f"][0])
    a_lag, b_lag, ov_mid = float(d["a_f"][0]), float(d["b_f"][0]), int(d["ov_mid_f"][0])
    if "median_offset_rf" in d:
        med_off = float(d["median_offset_rf"][0])
    else:
        with np.errstate(all="ignore"):
            med_off = float(np.nanmedian(mat_rise - mat_fall))

    raw_f, _ = splice_full_spiral(mat_fall, rev_len, dk, a_lag, b_lag, ov_mid, fs_native)
    raw_f = raw_f[::-1]

    sos_hp = signal.butter(3, config.HIGHPASS_HZ, "highpass", fs=fs_native, output="sos")
    vf_raw = differentiate(signal.sosfiltfilt(sos_hp, raw_f))

    balance = None
    wall_agreement = None
    declick_sweep = {}

    if rise_ok:
        raw_r, _ = splice_full_spiral(mat_rise, rev_len, dk, a_lag, b_lag, ov_mid, fs_native)
        raw_r = raw_r[::-1]
        raw_L, raw_R = (raw_r, raw_f) if med_off < 0 else (raw_f, raw_r)

        vel_L = dsp_chain(raw_L, fs_native, config.HIGHPASS_HZ, 10_000.0, config.DECLICK_K, False)
        vel_R = dsp_chain(raw_R, fs_native, config.HIGHPASS_HZ, 10_000.0, config.DECLICK_K, False)
        rms_l = float(np.sqrt(np.mean(vel_L**2)))
        rms_r = float(np.sqrt(np.mean(vel_R**2)))
        balance = {
            "rms_L": round(rms_l, 5),
            "rms_R": round(rms_r, 5),
            "L_over_R_db": round(20.0 * np.log10((rms_l + 1e-12) / (rms_r + 1e-12)), 2),
        }

        n = min(len(vel_L), len(vel_R))
        s0, s1 = n // 3, min(n, n // 3 + int(fs_native * 20))
        sa = (vel_L[s0:s1] - np.mean(vel_L[s0:s1])) / (np.std(vel_L[s0:s1]) + 1e-12)
        sb = (vel_R[s0:s1] - np.mean(vel_R[s0:s1])) / (np.std(vel_R[s0:s1]) + 1e-12)
        lag_curve = {}
        for lag in range(-20, 21):
            if lag > 0:
                c = float(np.mean(sa[lag:] * sb[:-lag]))
            elif lag < 0:
                c = float(np.mean(sa[:lag] * sb[-lag:]))
            else:
                c = float(np.mean(sa * sb))
            lag_curve[lag] = round(c, 4)
        best_lag = max(lag_curve, key=lambda k: abs(lag_curve[k]))

        if best_lag > 0:
            al_L, al_R = vel_L[best_lag:n], vel_R[: n - best_lag]
        elif best_lag < 0:
            al_L, al_R = vel_L[: n + best_lag], vel_R[-best_lag:n]
        else:
            al_L, al_R = vel_L[:n], vel_R[:n]
        fc, coh = signal.coherence(al_L, al_R, fs=fs_native, nperseg=min(4096, max(256, len(al_L) // 2)))
        coh_bands = {
            f"{lo}-{hi}Hz": round(float(np.mean(coh[(fc >= lo) & (fc <= hi)])), 3)
            for lo, hi in [(100, 500), (500, 1500), (1500, 3000), (3000, 5000), (5000, 8000)]
        }
        wall_agreement = {
            "corr_lag0": lag_curve[0],
            "best_lag_px": best_lag,
            "corr_at_best_lag": lag_curve[best_lag],
            "coherence_at_best_lag": coh_bands,
            "corr_around_zero": {str(k): lag_curve[k] for k in range(-12, 13)},
        }

        vr_raw = differentiate(signal.sosfiltfilt(sos_hp, raw_r))
        for k_val in (8.0, 12.0, 16.0, 20.0, 30.0):
            _, pf = declick(vf_raw, fs_native, k=k_val)
            _, pr = declick(vr_raw, fs_native, k=k_val)
            declick_sweep[f"k={k_val:.0f}"] = {"falling_pct": round(pf, 3), "rising_pct": round(pr, 3)}
    else:
        for k_val in (8.0, 12.0, 16.0, 20.0, 30.0):
            _, pf = declick(vf_raw, fs_native, k=k_val)
            declick_sweep[f"k={k_val:.0f}"] = {"falling_pct": round(pf, 3), "rising_pct": None}

    # Registration frame steps (camera step size, NOT seam error)
    reg_dxs = [abs(float(f["dx_from_prev"])) for f in reg["frames"][1:]]
    reg_dys = [float(f["dy_from_prev"]) for f in reg["frames"][1:]]
    reg_step_stats = {
        "dx_abs_median": round(float(np.median(reg_dxs)), 3),
        "dx_abs_p95": round(float(np.percentile(reg_dxs, 95)), 3),
        "dy_min": round(float(np.min(reg_dys)), 1),
        "dy_max": round(float(np.max(reg_dys)), 1),
        "n_frames": len(reg["frames"]),
    }

    # True residual seam corrections from tracking_report.json (if available)
    seam_stats = None
    tr_path = layer_cache / "tracking_report.json"
    if tr_path.exists():
        tr = load_json(tr_path)
        steps = tr.get("seam_steps", [])[1:]
        if steps:
            sdx = [abs(float(s["dx_step"])) for s in steps]
            sdy = [abs(float(s["dy_step"])) for s in steps]
            seam_stats = {
                "dx_abs_median_px": round(float(np.median(sdx)), 3),
                "dx_abs_p95_px": round(float(np.percentile(sdx, 95)), 3),
                "dy_abs_median_px": round(float(np.median(sdy)), 3),
                "dy_abs_p95_px": round(float(np.percentile(sdy, 95)), 3),
                "mean_edge_hit_pct": tr.get("mean_edge_hit_pct"),
                "groove_width_px": tr.get("groove_width_px"),
            }

    vel_f = dsp_chain(raw_f, fs_native, config.HIGHPASS_HZ, config.LOWPASS_HZ, config.DECLICK_K, False)
    tones = measure_frame_rate_tones(vel_f, fs_native, len(reg["frames"]), config.RPM)
    tr_data = load_json(tr_path) if tr_path.exists() else None
    t_cfg = _PROJECT.tracking if _PROJECT is not None else None
    rep = measure_repeatability(
        layer, min(repeat_pair, len(reg["frames"]) - 2), fs_native,
        fall_prep=t_cfg.fall_prep if t_cfg else "sqrt",
        dp_radius=t_cfg.dp_radius if t_cfg else 7,
        pred_alpha=t_cfg.pred_alpha if t_cfg else 0.20,
        shape_weight=t_cfg.shape_weight if t_cfg else _C.SHAPE_WEIGHT,
        shape_half_widths=t_cfg.shape_half_widths if t_cfg else _C.SHAPE_HALF_WIDTHS,
        use_shape=(t_cfg.readout != "edge") if t_cfg else True,
        project=_PROJECT,
    )

    report = {
        "layer": layer,
        "registration_file": reg_path.name,
        "rpm": config.RPM,
        "highpass_hz": config.HIGHPASS_HZ,
        "lowpass_hz": config.LOWPASS_HZ,
        "rev_len_px": rev_len,
        "fs_native": round(fs_native, 2),
        "rise_ok": rise_ok,
        "groove_width_px": round(float(d["groove_width_px"][0]), 2) if "groove_width_px" in d else None,
        "median_offset_rf_px": round(med_off, 2),
        "balance_no_declick": balance,
        "wall_agreement": wall_agreement,
        "declick_sweep_pct": declick_sweep,
        "residual_seam_stats": seam_stats,
        "registration_frame_steps": reg_step_stats,
        "frame_rate_tones": tones,
        "repeatability": rep,
    }
    report["checks"] = build_qa_checks(report, tr_data)
    if _PROJECT is not None:
        report["fingerprint"] = _fingerprint(_PROJECT, layer, repeat_pair)
    out_path = config.DEBUG_DIR / f"{layer}_metrics.json"
    save_json(out_path, report)

    return report


def _log_report(report: dict) -> None:
    balance = report["balance_no_declick"]
    wall_agreement = report["wall_agreement"]
    seam_stats = report["residual_seam_stats"]
    declick_sweep = report["declick_sweep_pct"]
    tones = report["frame_rate_tones"]
    rep = report["repeatability"]
    rise_ok, med_off = report["rise_ok"], report["median_offset_rf_px"]
    out_path = config.DEBUG_DIR / f"{report['layer']}_metrics.json"
    log.info(f"\n=== QA Metrics: '{report['layer']}' -> {out_path} ===")
    for chk in report["checks"]:
        log.info(f"  [{chk['status']}] {chk['name']}: {chk['value']} ({chk['detail']})")
    log.info(f"  rise_ok={rise_ok} | groove_width={report['groove_width_px']} px | offset_rf={med_off:+.2f} px")
    if balance and wall_agreement:
        log.info(f"  L/R balance (no declick): {balance['L_over_R_db']:+.2f} dB (rms_L={balance['rms_L']:.4f}, rms_R={balance['rms_R']:.4f})")
        log.info(f"  wall corr: lag=0 -> {wall_agreement['corr_lag0']:+.3f} | best lag={wall_agreement['best_lag_px']:+d} px -> {wall_agreement['corr_at_best_lag']:+.3f}")
        log.info(f"  coherence @ best lag: {wall_agreement['coherence_at_best_lag']}")
    if seam_stats:
        log.info(f"  residual seam steps: |dx| med={seam_stats['dx_abs_median_px']:.2f} px, |dy| med={seam_stats['dy_abs_median_px']:.2f} px | edgeHit={seam_stats['mean_edge_hit_pct']}")
    log.info(f"  declick % sweep: {declick_sweep}")
    log.info(f"  frame-rate tones ({tones['fundamental_hz']:.2f} Hz): {tones['db_above_local_floor']}")
    log.info(f"  repeatability SNR (dB): {rep.get('single_view_snr_db', rep)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, default=None, help="project.toml (default: ./project.toml if present)")
    p.add_argument("--layer", default="outer")
    p.add_argument("--repeat-pair", type=int, default=5)
    args = p.parse_args()

    global _PROJECT
    proj_path = default_project_path(args.project)
    _PROJECT = load_project(proj_path) if proj_path else None
    if _PROJECT is not None:
        _use_project(_PROJECT)
        if args.layer not in _PROJECT.layer_names:
            p.error(f"--layer must be one of {list(_PROJECT.layer_names)}, got {args.layer!r}")

    _log_report(compute_metrics(args.layer, args.repeat_pair))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()