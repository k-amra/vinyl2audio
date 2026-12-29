from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares

from vinyl2audio import legacy_config as config
from vinyl2audio.imaging.unwrap import unwrap_frame
from vinyl2audio.io import PipelineError, load_json, save_json
from vinyl2audio.tracking.edges import compute_sobel_x_clean, track_fixed_noncrossing
from vinyl2audio.tracking.seeds import detect_music_grooves_frame0
from vinyl2audio.settings import Project, default_project_path, load_project, resolve_npy_path
from vinyl2audio.dsp_utils import find_subpixel_lag

import logging

log = logging.getLogger(__name__)


def _resolve_npy(raw: str, project: Project | None) -> Path:
    return resolve_npy_path(raw, project) if project is not None else Path(raw)


def segment_ids(frames: list[dict]) -> list[int]:
    sid = 0
    out = [0]
    for i in range(1, len(frames)):
        if abs(float(frames[i]["cy"]) - float(frames[i - 1]["cy"])) > 1.0:
            sid += 1
        out.append(sid)
    return out


def _unwrap_to_raw90(x: np.ndarray, y: np.ndarray, f: dict, h_rot: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact inverse of imaging.unwrap.polar_unwrap_raw90 (scale=1.0, arange * step)."""
    cx, cy, r_min, r_ref = float(f["cx"]), float(f["cy"]), float(f["r_min"]), float(f["r_ref"])
    th_mid = np.arctan2(h_rot * 0.5 - cy, r_ref)
    th_half = np.arctan2(h_rot * 0.52, r_ref)
    th0 = th_mid - th_half
    dth = 1.0 / r_ref
    r = r_min + x
    th = th0 + y * dth
    return cx + r * np.cos(th), cy + r * np.sin(th)


def _undistort_radial(
    u_d: np.ndarray, v_d: np.ndarray, k1: float, k2: float, u0: float, v0: float, r_norm: float
) -> tuple[np.ndarray, np.ndarray]:
    """Invert u_d = u0 + (u - u0) * (1 + k1*r^2 + k2*r^4) by fixed-point iteration."""
    if k1 == 0.0 and k2 == 0.0:
        return u_d, v_d
    du_d = (u_d - u0) / r_norm
    dv_d = (v_d - v0) / r_norm
    du, dv = du_d.copy(), dv_d.copy()
    for _ in range(4):
        r2 = du * du + dv * dv
        fac = 1.0 + k1 * r2 + k2 * r2 * r2
        du = du_d / fac
        dv = dv_d / fac
    return u0 + du * r_norm, v0 + dv * r_norm


def _rectify_tilt(u: np.ndarray, v: np.ndarray, g1: float, g2: float, u0: float, v0: float, r_norm: float):
    """Map observed tilted sensor (u, v) -> flat plane (u_f, v_f)."""
    if g1 == 0.0 and g2 == 0.0:
        return u, v
    du = (u - u0) / r_norm
    dv = (v - v0) / r_norm
    denom = 1.0 + g1 * du + g2 * dv
    return u0 + (du / denom) * r_norm, v0 + (dv / denom) * r_norm


def assert_unrectified(frames: list[dict], layer: str = "") -> None:
    """Guard: tilt fitting assumes an unrectified registration (g1 == g2 == 0).

    Re-running on an already-rectified registration.json (e.g. after
    `register --centers-json`) would silently double-rectify; fail loudly.
    """
    for f in frames:
        if float(f.get("g1", 0.0)) != 0.0 or float(f.get("g2", 0.0)) != 0.0:
            raise PipelineError(
                f"registration.json for layer '{layer}' is already tilt-rectified (g1/g2 != 0); "
                "refusing to refit tilt on rectified pixels. Re-run the polar registration stage first."
            )


def collect_clean_pairs(layer: str, stride: int = 2, project: Project | None = None) -> tuple[dict, list[dict], list[int]]:
    reg_path = config.CACHE_DIR / layer / "registration.json"
    if not reg_path.is_file():
        hint = str(project.root / "project.toml") if project is not None else "<project.toml>"
        raise PipelineError(f"Missing {reg_path}; run `vinyl2audio register {hint} --layer {layer}` first.")
    reg = load_json(reg_path)
    frames = reg["frames"]
    assert_unrectified(frames, layer)
    seg_ids = segment_ids(frames)
    pitch = float(reg["median_pitch_px"])
    search_r = max(10, min(14, int(round(pitch * config.SEARCH_RADIUS_FRAC))))
    h_raw, w_raw = np.load(_resolve_npy(frames[0]["npy"], project), mmap_mode="r").shape[:2]
    h_rot, w_rot = int(w_raw), int(h_raw)

    pair_indices = [i for i in range(0, len(frames) - 1, stride) if seg_ids[i] == seg_ids[i + 1]]
    pairs: list[dict] = []
    log.info(f"Sampling {len(pair_indices)} clean intra-segment pairs from '{layer}' (rot90={w_rot}x{h_rot})...")

    for pi in pair_indices:
        fa, fb = frames[pi], frames[pi + 1]
        ra, ma = unwrap_frame(np.load(_resolve_npy(fa["npy"], project)).astype(np.float32), fa)
        rb, mb = unwrap_frame(np.load(_resolve_npy(fb["npy"], project)).astype(np.float32), fb)
        ga = -compute_sobel_x_clean(ra)
        gb = -compute_sobel_x_clean(rb)

        seeds = detect_music_grooves_frame0(ga, ma, pitch)
        # Skip innermost chorus grooves (known V-bottom jumps)
        seeds = seeds[len(seeds) // 4 :]
        la = track_fixed_noncrossing(ga, ma, seeds, ra.shape[0] // 2, search_r, pred_alpha=0.35)

        ty_rel = float(fb["ty"] - fa["ty"])
        tx_rel = float(fb["tx"] - fa["tx"])
        ov0 = max(0, int(np.ceil(ty_rel + 150)))
        ov1 = min(ra.shape[0], int(np.floor(ty_rel + rb.shape[0] - 150)))
        if ov1 - ov0 < 1000:
            continue
        ym_a = (ov0 + ov1) // 2
        ok_seed = np.isfinite(la[:, ym_a])
        if ok_seed.sum() < 15:
            continue
        la_ok = la[ok_seed]
        seeds_b = np.clip(la_ok[:, ym_a] - tx_rel, 2.0, rb.shape[1] - 3.0)
        lb = track_fixed_noncrossing(gb, mb, seeds_b, int(round(ym_a - ty_rel)), search_r, pred_alpha=0.35)

        y_grid = np.arange(ov0, ov1, dtype=np.float64)
        y_src = np.arange(rb.shape[0], dtype=np.float64)
        # Longer 3-chunk windows (~730 rows each) cut lag_y variance sharply
        n_chunks = 3
        edges = np.linspace(0, ov1 - ov0, n_chunks + 1, dtype=int)
        xas, yas, xbs, ybs = [], [], [], []
        for g_idx in range(len(seeds_b)):
            a_s = la_ok[g_idx, ov0:ov1]
            b_s = np.interp(y_grid - ty_rel, y_src, lb[g_idx] + tx_rel, left=np.nan, right=np.nan)
            for ci in range(n_chunks):
                s0, s1 = int(edges[ci]), int(edges[ci + 1])
                ac, bc = a_s[s0:s1], b_s[s0:s1]
                mc = np.isfinite(ac) & np.isfinite(bc)
                if mc.sum() < 400:
                    continue
                lag = find_subpixel_lag(ac, bc, max_lag=16)
                if abs(lag) >= 15.0:
                    continue
                y_sub = y_grid[s0:s1]
                b_al = np.interp(y_sub - ty_rel - lag, y_src, lb[g_idx], left=np.nan, right=np.nan)
                m2 = np.isfinite(ac) & np.isfinite(b_al)
                if m2.sum() < 350:
                    continue
                dx_med = float(np.median(ac[m2] - (b_al[m2] + tx_rel)))
                # Reject tracks that hopped V-bottom / neighbor groove
                if float(np.median(np.abs((ac[m2] - (b_al[m2] + tx_rel)) - dx_med))) > 1.2:
                    continue
                ya = float(np.median(y_sub[m2]))
                yb = ya - ty_rel - lag
                xas.append(float(np.median(ac[m2])))
                yas.append(ya)
                xbs.append(float(np.median(b_al[m2])))
                ybs.append(yb)

        if len(xas) >= 30:
            xas_a, yas_a, xbs_a, ybs_a = map(np.array, (xas, yas, xbs, ybs))
            ua, va = _unwrap_to_raw90(xas_a, yas_a, fa, h_rot)
            ub, vb = _unwrap_to_raw90(xbs_a, ybs_a, fb, h_rot)
            pairs.append({
                "pi": pi, "seg": seg_ids[pi], "label": f"{pi:02d}->{pi+1:02d}",
                "ua": ua, "va": va, "ub": ub, "vb": vb,
                "xa": xas_a, "ya": yas_a, "xb": xbs_a, "yb": ybs_a,
                "dr_init": tx_rel, "dth_init": ty_rel / float(fa["r_ref"]),
            })

    segs = sorted(set(seg_ids))
    meta = {
        "h_rot": h_rot, "w_rot": w_rot, "r_ref": float(reg["r_ref"]),
        "cx_init": [float(frames[seg_ids.index(s)]["cx"]) for s in segs],
        "cy_init": [float(frames[seg_ids.index(s)]["cy"]) for s in segs],
    }
    return meta, pairs, segs


def print_per_pair_table(meta: dict, pairs: list[dict]) -> None:
    u0, v0 = meta["w_rot"] * 0.5, meta["h_rot"] * 0.5
    log.info("\n=== Per-pair Scale & Overlap Slope (check constant vs sinusoidal vs seg jump) ===")
    log.info(f"{'Pair':<8} | {'Seg':>3} | {'Pts':>4} | {'scale(A->B)':>11} | {'dx_slope(/1k)':>13} | {'dy_slope(/1k)':>13} | {'dx_vs_x(/1k)':>12}")
    log.info("-" * 80)
    scales = []
    for pr in pairs:
        src = np.column_stack([pr["ua"] - u0, pr["va"] - v0])
        dst = np.column_stack([pr["ub"] - u0, pr["vb"] - v0])
        Ms, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
        sc = float(np.hypot(Ms[0, 0], Ms[1, 0])) if Ms is not None else float("nan")
        scales.append(sc)
        dx = pr["xa"] - pr["xb"] - pr["dr_init"]
        dy = (pr["ya"] - pr["yb"]) - pr["dth_init"] * meta["r_ref"]
        dx_sy = float(np.polyfit(pr["ya"] - np.mean(pr["ya"]), dx, 1)[0] * 1000.0)
        dy_sy = float(np.polyfit(pr["ya"] - np.mean(pr["ya"]), dy, 1)[0] * 1000.0)
        dx_sx = float(np.polyfit(pr["xa"] - np.mean(pr["xa"]), dx, 1)[0] * 1000.0)
        log.info(f"{pr['label']:<8} | {pr['seg']:3d} | {len(dx):4d} | {sc:11.6f} | {dx_sy:+12.3f}  | {dy_sy:+12.3f}  | {dx_sx:+11.3f}")
    sc_a = np.array(scales)
    log.info(f"Summary: scale median={np.nanmedian(sc_a):.6f}, std={np.nanstd(sc_a):.6f}, frac<1.0 = {int(np.sum(sc_a < 1.0))}/{len(sc_a)}")


def fit_global(meta: dict, pairs: list[dict], segs: list[int], fit_cx: bool, fit_cy: bool, fit_tilt: bool, fit_k1: bool, tan_w: float = 0.25):
    u0, v0 = meta["w_rot"] * 0.5, meta["h_rot"] * 0.5
    r_norm = float(np.hypot(u0, v0))
    r_ref = meta["r_ref"]
    n_s, n_p = len(segs), len(pairs)
    s_map = {s: i for i, s in enumerate(segs)}

    # [g1, g2, k1, cx_0.., cy_0.., dr_0.., dth_0..]
    p0 = np.concatenate([
        [0.0, 0.0, 0.0],
        meta["cx_init"],
        meta["cy_init"],
        [pr["dr_init"] for pr in pairs],
        [-pr["dth_init"] for pr in pairs],
    ])
    active = np.zeros_like(p0, dtype=bool)
    pair_segs = {pr["seg"] for pr in pairs}
    has_pairs = np.array([s in pair_segs for s in segs], dtype=bool)
    for i, s in enumerate(segs):
        if not has_pairs[i] and (fit_cx or fit_cy):
            log.warning(
                "  [tilt] Segment %d has zero intra-segment pairs; keeping initial SIFT (cx=%.1f, cy=%.1f).",
                s, meta["cx_init"][i], meta["cy_init"][i],
            )
    active[0:2] = fit_tilt
    active[2] = fit_k1
    active[3 : 3 + n_s] = fit_cx & has_pairs
    active[3 + n_s : 3 + 2 * n_s] = fit_cy & has_pairs
    active[3 + 2 * n_s :] = True

    def unpack(v):
        full = p0.copy()
        full[active] = v
        return full

    def resid(full, split=False):
        g1, g2, k1 = float(full[0]), float(full[1]), float(full[2])
        cxs = full[3 : 3 + n_s]
        cys = full[3 + n_s : 3 + 2 * n_s]
        drs = full[3 + 2 * n_s : 3 + 2 * n_s + n_p]
        dths = full[3 + 2 * n_s + n_p :]
        rr_l, rt_l = [], []
        for idx, pr in enumerate(pairs):
            si = s_map[pr["seg"]]
            cx, cy = cxs[si], cys[si]
            ua, va = _undistort_radial(pr["ua"], pr["va"], k1, 0.0, u0, v0, r_norm)
            ub, vb = _undistort_radial(pr["ub"], pr["vb"], k1, 0.0, u0, v0, r_norm)
            ua, va = _rectify_tilt(ua, va, g1, g2, u0, v0, r_norm)
            ub, vb = _rectify_tilt(ub, vb, g1, g2, u0, v0, r_norm)
            ra = np.hypot(ua - cx, va - cy)
            rb = np.hypot(ub - cx, vb - cy)
            ta = np.arctan2(va - cy, ua - cx)
            tb = np.arctan2(vb - cy, ub - cx)
            rr_l.append(ra - rb - drs[idx])
            rt_l.append(r_ref * ((tb - ta - dths[idx] + np.pi) % (2.0 * np.pi) - np.pi))
        if split:
            return np.concatenate(rr_l), np.concatenate(rt_l)
        return np.concatenate(rr_l + [tan_w * np.concatenate(rt_l)])

    res = least_squares(lambda v: resid(unpack(v)), p0[active], x_scale="jac", loss="soft_l1", f_scale=0.35)
    full = unpack(res.x)
    dr, dt = resid(full, split=True)
    return {
        "g1": float(full[0]), "g2": float(full[1]), "k1": float(full[2]),
        "cxs": [float(v) for v in full[3 : 3 + n_s]],
        "cys": [float(v) for v in full[3 + n_s : 3 + 2 * n_s]],
        "rad_rms": float(np.sqrt(np.mean(dr**2))),
        "rad_mad": float(1.4826 * np.median(np.abs(dr))),
        "tan_rms": float(np.sqrt(np.mean(dt**2))),
        "tan_mad": float(1.4826 * np.median(np.abs(dt))),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, default=None, help="project.toml (default: ./project.toml if present)")
    p.add_argument("--layer", default="outer")
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--fix-cy", action="store_true", help="Keep SIFT cy (fit cx + tilt only)")
    p.add_argument("--save-geom", type=Path, default=None, help="Save fitted cxs/cys/g1/g2 JSON for polar registration --centers-json")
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

    fit_tilt(args.layer, stride=args.stride, fix_cy=args.fix_cy, save_geom=args.save_geom, project=project)


def fit_tilt(layer: str, stride: int = 2, fix_cy: bool = False, save_geom: Path | None = None, project: Project | None = None):
    """Fit tilt/center models for one layer; optionally save the chosen model as geom JSON."""
    meta, pairs, segs = collect_clean_pairs(layer, stride=stride, project=project)
    print_per_pair_table(meta, pairs)

    models = [
        ("baseline (SIFT cx, cy)", False, False, False, False),
        ("fit cx only (SIFT cy)", True, False, False, False),
        ("fit (cx, cy)", True, True, False, False),
        ("fit tilt (g1, g2) only", False, False, True, False),
        ("fit cx + tilt (g1, g2)", True, False, True, False),
        ("fit (cx, cy) + tilt (g1, g2)", True, True, True, False),
        ("fit (cx, cy) + tilt + k1", True, True, True, True),
    ]
    log.info("\n=== Global Tilt / Center / Distortion Ablation (tan weight = 0.25) ===")
    log.info(f"{'Model':<30} | {'rad RMS':>7} | {'rad MAD':>7} | {'tan RMS':>7} | {'tan MAD':>7} | {'g1':>9} | {'g2':>9} | {'k1(%)':>7}")
    log.info("-" * 105)
    saved_model = None
    results = []
    for name, fcx, fcy, ft, fk in models:
        r = fit_global(meta, pairs, segs, fcx, fcy, ft, fk)
        results.append((name, r))
        if (fix_cy and name == "fit cx + tilt (g1, g2)") or (not fix_cy and name == "fit (cx, cy) + tilt (g1, g2)"):
            saved_model = (name, r)
        log.info(
            f"{name:<30} | {r['rad_rms']:7.3f} | {r['rad_mad']:7.3f} | {r['tan_rms']:7.3f} | {r['tan_mad']:7.3f} | "
            f"{r['g1']:+9.6f} | {r['g2']:+9.6f} | {100*r['k1']:+6.3f}%"
        )
        if name == "fit (cx, cy) + tilt + k1":
            log.info("  -> centers:")
            for i, s in enumerate(segs):
                log.info(f"     seg {s}: cx {meta['cx_init'][i]:+.1f} -> {r['cxs'][i]:+.1f} (d={r['cxs'][i]-meta['cx_init'][i]:+.1f}), "
                      f"cy {meta['cy_init'][i]:+.1f} -> {r['cys'][i]:+.1f} (d={r['cys'][i]-meta['cy_init'][i]:+.1f})")

    if save_geom is not None and saved_model is not None:
        m_name, r = saved_model
        save_json(save_geom, {"layer": layer, "model": m_name, "segs": segs,
                              "cxs": r["cxs"], "cys": r["cys"], "g1": r["g1"], "g2": r["g2"]})
        log.info(f"Saved {save_geom} ({m_name})")
    return meta, pairs, segs, results, saved_model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
