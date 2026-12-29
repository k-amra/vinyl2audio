from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares

from vinyl2audio import legacy_config as config
from vinyl2audio.imaging.unwrap import polar_unwrap_raw90
from vinyl2audio.io import PipelineError, load_json, save_json
from vinyl2audio.registration.features import make_polar_y_feature
from vinyl2audio.registration.tilt import segment_ids
from vinyl2audio.tracking.edges import compute_sobel_x_clean, track_fixed_noncrossing
from vinyl2audio.tracking.seeds import detect_music_grooves_frame0
from vinyl2audio.settings import Project, default_project_path, load_project, resolve_npy_path
from vinyl2audio.dsp_utils import find_subpixel_lag_and_corr

import logging

log = logging.getLogger(__name__)


def _resolve_npy(raw: str, project: Project | None) -> Path:
    return resolve_npy_path(raw, project) if project is not None else Path(raw)


def _coarse_multipatch(
    fa: dict, fb: dict, r_min: float, r_max: float, r_ref: float, g1: float, g2: float, scale: float = 0.25,
    project: Project | None = None,
) -> tuple[float, float, float, int]:
    """Multi-patch consensus NCC on tilt-rectified frames (handles wide cross-seg shifts & LOOP)."""
    ra = np.load(_resolve_npy(fa["npy"], project)).astype(np.float32)
    rb = np.load(_resolve_npy(fb["npy"], project)).astype(np.float32)
    ua, ma = polar_unwrap_raw90(ra, float(fa["cx"]), float(fa["cy"]), r_min, r_max, r_ref,
                                scale=scale, interpolation=cv2.INTER_LINEAR, g1=g1, g2=g2)
    ub, mb = polar_unwrap_raw90(rb, float(fb["cx"]), float(fb["cy"]), r_min, r_max, r_ref,
                                scale=scale, interpolation=cv2.INTER_LINEAR, g1=g1, g2=g2)
    feat_a = make_polar_y_feature(ua, ma, blur_y=25)
    feat_b = make_polar_y_feature(ub, mb, blur_y=25)
    ha, wa = feat_a.shape
    hb, wb = feat_b.shape
    ph = max(90, min(int(0.14 * min(ha, hb)), 220))
    pw = max(120, min(int(0.32 * min(wa, wb)), 360))

    cands: list[tuple[float, float, float]] = []
    # Skip far-left noisy chorus band; search mid & outer clean bands
    px_fracs = (0.35, 0.52, 0.68)
    py_fracs = (0.08, 0.18, 0.30, 0.44, 0.58, 0.72)

    for pxf in px_fracs:
        px_b = int(np.clip(wb * pxf - pw * 0.5, 4, wb - pw - 4))
        for pyf in py_fracs:
            py_b = int(hb * pyf)
            if py_b + ph >= hb or np.mean(mb[py_b : py_b + ph, px_b : px_b + pw] > 127) < 0.90:
                continue
            tpl = feat_b[py_b : py_b + ph, px_b : px_b + pw]
            if float(np.std(tpl)) < 1e-4:
                continue
            res = cv2.matchTemplate(feat_a, tpl, cv2.TM_CCOEFF_NORMED)
            _, mv, _, (mx, my) = cv2.minMaxLoc(res)
            if np.mean(ma[my : my + ph, mx : mx + pw] > 127) >= 0.85:
                cands.append((float(mv), (mx - px_b) / scale, (my - py_b) / scale))

    if not cands:
        return 0.0, 0.0, -1.0, 0

    best_sum, best_inl = -1e9, []
    for _, dx0, dy0 in cands:
        inl = [c for c in cands if abs(c[1] - dx0) <= 24.0 and abs(c[2] - dy0) <= 24.0]
        ssum = sum(max(0.0, c[0]) for c in inl)
        if ssum > best_sum:
            best_sum, best_inl = ssum, inl

    dx = float(np.median([c[1] for c in best_inl]))
    dy = float(np.median([c[2] for c in best_inl]))
    top = sorted([c[0] for c in best_inl], reverse=True)
    return dx, dy, float(np.mean(top[: min(3, len(top))])), len(best_inl)


def _refine_with_grooves(
    fa: dict, fb: dict, r_min: float, r_max: float, r_ref: float, g1: float, g2: float,
    dx0: float, dy0: float, pitch: float,
    project: Project | None = None,
) -> tuple[float, float, float, float, int]:
    """Refine (dx0, dy0) directly on tracked grooves (0.15 px precision)."""
    ra, ma = polar_unwrap_raw90(np.load(_resolve_npy(fa["npy"], project)).astype(np.float32), float(fa["cx"]), float(fa["cy"]),
                                r_min, r_max, r_ref, scale=1.0, interpolation=cv2.INTER_CUBIC, g1=g1, g2=g2)
    rb, mb = polar_unwrap_raw90(np.load(_resolve_npy(fb["npy"], project)).astype(np.float32), float(fb["cx"]), float(fb["cy"]),
                                r_min, r_max, r_ref, scale=1.0, interpolation=cv2.INTER_CUBIC, g1=g1, g2=g2)
    ga = -compute_sobel_x_clean(ra)
    gb = -compute_sobel_x_clean(rb)
    search_r = max(10, min(14, int(round(pitch * config.SEARCH_RADIUS_FRAC))))

    # Track mid/outer grooves (avoid innermost noisy band)
    seeds = detect_music_grooves_frame0(ga, ma, pitch)
    seeds = seeds[len(seeds) // 5 :]
    if len(seeds) < 10:
        return dx0, dy0, 99.0, 0.0, 0
    la = track_fixed_noncrossing(ga, ma, seeds, ra.shape[0] // 2, search_r, pred_alpha=0.35)

    ov0 = max(0, int(np.ceil(dy0 + 120)))
    ov1 = min(ra.shape[0], int(np.floor(dy0 + rb.shape[0] - 120)))
    if ov1 - ov0 < 400:
        return dx0, dy0, 99.0, 0.0, 0

    ym_a = (ov0 + ov1) // 2
    ok = np.isfinite(la[:, ym_a])
    if ok.sum() < 10:
        return dx0, dy0, 99.0, 0.0, 0
    la_ok = la[ok]
    # Exact coarse shift sign: x_B = x_A - dx0
    seeds_b = np.clip(la_ok[:, ym_a] - dx0, 2.0, rb.shape[1] - 3.0)
    lb = track_fixed_noncrossing(gb, mb, seeds_b, int(np.clip(round(ym_a - dy0), 20, rb.shape[0] - 21)),
                                    search_r, pred_alpha=0.35)

    y_grid = np.arange(ov0, ov1, dtype=np.float64)
    y_src = np.arange(rb.shape[0], dtype=np.float64)
    lags, nccs, dxs = [], [], []
    for gi in range(len(seeds_b)):
        a_s = la_ok[gi, ov0:ov1]
        b_s = np.interp(y_grid - dy0, y_src, lb[gi] + dx0, left=np.nan, right=np.nan)
        m = np.isfinite(a_s) & np.isfinite(b_s)
        if m.sum() < 300:
            continue
        lag, ncc = find_subpixel_lag_and_corr(a_s, b_s, max_lag=24)
        if ncc >= 0.25 and abs(lag) < 23.0:
            lags.append(lag)
            nccs.append(ncc)
            ba = np.interp(y_grid - dy0 - lag, y_src, lb[gi] + dx0, left=np.nan, right=np.nan)
            m2 = np.isfinite(a_s) & np.isfinite(ba)
            if m2.sum() >= 250:
                dxs.append(float(np.median(a_s[m2] - ba[m2])))

    if len(dxs) < 8:
        return dx0, dy0, 99.0, float(np.median(nccs)) if nccs else 0.0, len(dxs)

    dx_med = float(np.median(dxs))
    lag_med = float(np.median(lags))
    mad = float(1.4826 * np.median(np.abs(np.array(dxs) - dx_med)))
    return dx0 + dx_med, dy0 + lag_med, mad, float(np.median(nccs)), len(dxs)


def refine_layer(layer: str, geom_path: Path, save: bool = True, project: Project | None = None) -> Path | None:
    """Groove-refined global registration for one layer; writes registration_global.json when save."""
    cache = config.CACHE_DIR / layer
    hint = str(project.root / "project.toml") if project is not None else "<project.toml>"
    reg_path = cache / "registration.json"
    if not reg_path.is_file():
        raise PipelineError(f"Missing {reg_path}; run `vinyl2audio register {hint} --layer {layer}` first.")
    reg = load_json(reg_path)
    if not Path(geom_path).is_file():
        raise PipelineError(f"Missing {geom_path}; run `vinyl2audio tilt {hint} --layer {layer}` first.")
    cal = load_json(geom_path)
    frames = reg["frames"]
    n = len(frames)
    segs = segment_ids(frames)
    pitch = float(reg["median_pitch_px"])
    g1, g2 = float(cal["g1"]), float(cal["g2"])
    w_rot = float(np.load(_resolve_npy(frames[0]["npy"], project), mmap_mode="r").shape[0])
    r_min = -min(float(c) for c in cal["cxs"]) + 50.0
    r_max = -max(float(c) for c in cal["cxs"]) + w_rot - 44.0
    r_ref = 0.5 * (r_min + r_max)
    exp_rev = 2.0 * np.pi * r_ref

    log.info(f"=== Global groove-refined registration: '{layer}' ({n} frames, g1={g1:+.5f}, g2={g2:+.5f}, exp_rev={exp_rev:.1f}) ===")
    placed_geom = [
        {**f, "cx": float(cal["cxs"][segs[i]]), "cy": float(cal["cys"][segs[i]]), "g1": g1, "g2": g2}
        for i, f in enumerate(frames)
    ]

    dxs, dys, mads, nccs = [], [], [], []
    for i in range(n):
        j = (i + 1) % n
        tag = "LOOP" if j == 0 else f"{i:02d}->{j:02d}"
        dx0, dy0, score0, inl0 = _coarse_multipatch(placed_geom[i], placed_geom[j], r_min, r_max, r_ref, g1, g2, project=project)
        dx, dy, mad, ncc, ng = _refine_with_grooves(
            placed_geom[i], placed_geom[j], r_min, r_max, r_ref, g1, g2, dx0, dy0, pitch, project=project
        )
        dxs.append(dx)
        dys.append(dy)
        mads.append(mad)
        nccs.append(ncc)
        seg_flag = " [SEG]" if segs[i] != segs[j] else ""
        log.info(f"  {tag:<6}{seg_flag:<6} | coarse=({dx0:+6.1f},{dy0:+7.1f}, ncc={score0:.2f}, inl={inl0:2d}) -> "
              f"fine=({dx:+6.2f},{dy:+7.2f}) | MAD={mad:5.2f} px | g_ncc={ncc:.3f} (n={ng:2d})")

    txs = np.concatenate([[0.0], np.cumsum(dxs[:-1])])
    tys = np.concatenate([[0.0], np.cumsum(dys[:-1])])
    rev_len = float(np.sum(dys))
    v_tx = float(np.sum(dxs))
    err_pct = 100.0 * (rev_len - exp_rev) / exp_rev
    log.info(f"\n=== Closure summary ===")
    log.info(f"  sum(dy) = {rev_len:.1f} px vs 2pi*r_ref = {exp_rev:.1f} px (err = {err_pct:+.3f}%)")
    log.info(f"  sum(dx) = v_tx = {v_tx:+.2f} px (tx range: [{txs.min():+.1f}, {txs.max():+.1f}])")

    # Orbit residual per segment
    thetas = 2.0 * np.pi * (tys / rev_len)
    A, b, s_list = [], [], []
    for i in range(n - 1):
        if segs[i] == segs[i + 1] and mads[i] < 1.0:
            A.append([np.cos(thetas[i + 1]) - np.cos(thetas[i]), np.sin(thetas[i + 1]) - np.sin(thetas[i])])
            b.append(dxs[i])
            s_list.append(segs[i])
    if len(A) >= 5:
        A_a, b_a = np.array(A), np.array(b)
        q = least_squares(lambda v: A_a @ v - b_a, [0.0, 0.0], loss="soft_l1", f_scale=1.0).x
        res_dx = b_a - A_a @ q
        log.info(f"  Orbit fit: ex={q[0]:+.1f}, ey={q[1]:+.1f} (amp={np.hypot(q[0], q[1]):.1f} px)")
        for s_id in sorted(set(s_list)):
            vals = [res_dx[k] for k, s in enumerate(s_list) if s == s_id]
            log.info(f"    seg {s_id}: mean(dx - orb) = {np.mean(vals):+.2f} px/frame, MAD = {1.4826*np.median(np.abs(vals)):.2f} px")

    if save:
        out_frames = []
        for i, f in enumerate(placed_geom):
            out_frames.append({
                **f,
                "r_min": float(r_min), "r_max": float(r_max), "r_ref": float(r_ref),
                "tx": float(txs[i]), "ty": float(tys[i]),
                "dx_from_prev": 0.0 if i == 0 else float(dxs[i - 1]),
                "dy_from_prev": 0.0 if i == 0 else float(dys[i - 1]),
                "fine_cc": 1.0 if i == 0 else float(nccs[i - 1]),
            })
        out = {
            **reg,
            "r_min": float(r_min), "r_max": float(r_max), "r_ref": float(r_ref),
            "g1": g1, "g2": g2, "expected_rev_px": float(exp_rev),
            "frames": out_frames,
            "median_dy": float(np.median(np.abs(dys[:-1]))),
            "loop_closure": {
                "closed": bool(mads[-1] < 2.0 and nccs[-1] >= 0.25 and abs(err_pct) < 2.0),
                "score": float(nccs[-1]), "fine_cc": float(nccs[-1]),
                "dx_last_to_first": float(dxs[-1]), "dy_last_to_first": float(dys[-1]),
                "virtual_first_tx": float(v_tx), "virtual_first_ty": float(rev_len),
                "rev_length_px": float(rev_len),
            },
        }
        out_path = cache / "registration_global.json"
        save_json(out_path, out)
        log.info(f"Saved {out_path}")
    return out_path if save else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, default=None, help="project.toml (default: ./project.toml if present)")
    p.add_argument("--layer", default="middle")
    p.add_argument("--geom", type=Path, required=True, help="fitted_geom_fixcy.json")
    p.add_argument("--save", action="store_true", help="Write cache/{layer}/registration_global.json")
    args = p.parse_args()

    proj_path = default_project_path(args.project)
    project = load_project(proj_path) if proj_path else None
    if project is not None:
        config.RAW_DIR, config.CACHE_DIR, config.DEBUG_DIR, config.OUT_DIR = (
            project.raw_dir, project.cache_dir, project.debug_dir, project.out_dir)
        config.SEARCH_RADIUS_FRAC = project.tracking.search_radius_frac
        config.MIN_PEAK_DIST_FRAC = project.tracking.min_peak_dist_frac
        if args.layer not in project.layer_names:
            p.error(f"--layer must be one of {list(project.layer_names)}, got {args.layer!r}")

    refine_layer(args.layer, args.geom, save=args.save, project=project)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
