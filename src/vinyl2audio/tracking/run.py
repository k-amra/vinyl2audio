from __future__ import annotations

import warnings
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from vinyl2audio.imaging.unwrap import unwrap_frame
from vinyl2audio.io import PipelineError, load_registration_global, save_json
from vinyl2audio.dsp_utils import fill_nans_1d
from vinyl2audio.settings import Project, resolve_npy_path
from vinyl2audio.tracking import constants as _C
from vinyl2audio.tracking import dp as _dp
from vinyl2audio.tracking.dp import smooth_path, dp_refine
from vinyl2audio.tracking.edges import (
    compute_rise_image, compute_sobel_x_clean, measure_widths, track_fixed_noncrossing)
from vinyl2audio.tracking.fusion import fuse_views
from vinyl2audio.tracking.loop import fit_loop_geometry
from vinyl2audio.tracking.offpicture import off_picture
from vinyl2audio.tracking.repair import repair_walls
from vinyl2audio.tracking.seeds import (
    check_seam_groove_shift, estimate_seam_shifts, home_from_matrix, seeds_from_matrix,
    write_matrix_frame, detect_music_grooves_frame0)
from vinyl2audio.tracking.result import TrackingResult
from vinyl2audio.tracking.shape import match_shape
from vinyl2audio.viz.overlays import save_overlay


import logging

log = logging.getLogger(__name__)


def _load_registration(layer: str, layer_cache: Path, search_radius_frac: float,
                       project_name_hint: str = ""):
    reg_path, reg = load_registration_global(layer_cache, project_name_hint)
    log.info(f"Using registration: {reg_path}")
    frames = reg["frames"]
    pitch = float(reg["median_pitch_px"])
    search_r = max(10, min(14, int(round(pitch * search_radius_frac))))
    loop = reg["loop_closure"]
    if not loop.get("closed"):
        raise PipelineError(f"Layer '{layer}' loop closure is not closed; re-run `vinyl2audio refine <project.toml> --layer {layer}`.")
    return reg_path, frames, pitch, loop, search_r


def frame_gradients(rot, rise_cap, close_w, rise_prep, fall_prep):
    gx_neg = -compute_sobel_x_clean(rot)
    gx_rise = compute_sobel_x_clean(compute_rise_image(rot, rise_cap, close_w, prep=rise_prep))
    if fall_prep == "sqrt":
        gx_fall = -compute_sobel_x_clean(np.sqrt(np.maximum(rot, 0.0)))
    elif fall_prep == "log2":
        gx_fall = -compute_sobel_x_clean(np.log1p(np.maximum(rot, 0.0) * 2.0))
    else:
        gx_fall = gx_neg
    return gx_neg, gx_rise, gx_fall


def track_fall(gx_fall, gx_neg, mask, seeds, y_seed, anchor, *,
               search_r, pred_alpha, refine_r_fall, dp_radius,
               fall_wide_r: int = _C.FALL_WIDE_R, half_sep: int = _C.DEFAULT_HALF_SEP):
    # Row-by-row pass without a home anchor, with a wide window (search_r) and a
    # slow EMA (pred_alpha). Its output is only used for the common-mode motion.
    coarse = track_fixed_noncrossing(
        gx_fall, mask, seeds, y_seed, search_r, pred_alpha=pred_alpha,
        refine_grad=gx_neg if refine_r_fall > 0 else None, refine_r=refine_r_fall,
        dp=False, half_sep=half_sep,
    )
    # The row-by-row path is sticky: once on an inner step it stays there, and later
    # frames inherit it. Keep only its motion common to all grooves, and search a wide
    # band around each groove's own home position with the global optimiser.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        common = np.nanmedian(coarse - anchor[:, None], axis=0)
    common = ndimage.median_filter(fill_nans_1d(common), 201, mode="nearest")
    rigid = anchor[:, None] + common[None, :]
    rigid[~np.isfinite(coarse).any(axis=1)] = np.nan
    wide = dp_refine(gx_fall, mask, rigid, radius=max(dp_radius, fall_wide_r), off_cost=0.0012, half_sep=half_sep)[0]
    return dp_refine(gx_fall, mask, smooth_path(wide, 41), radius=dp_radius, half_sep=half_sep)


def _shape_readout(rot, mask, loc_f, loc_r, *, readout, use_shape,
                   shape_weight: float = _C.SHAPE_WEIGHT,
                   shape_half_widths: tuple[int, ...] = _C.SHAPE_HALF_WIDTHS):
    """Audio tracks: blend of edge tracks (loc_*) with shape-matched tracks.

    The edge tracks keep steering frame-to-frame seeding; the audio comes from
    the shape-matched tracks returned here.
    """
    # Experimental readouts (template_grad/half_height) live in research/readout_experiments.py;
    # the shipping path is blend_shape, so anything else falls back to it.
    if readout not in ("blend_shape", "shape", "edge"):
        readout = "blend_shape"
    out_f, out_r = loc_f, loc_r
    if use_shape and readout in ("blend_shape", "shape"):
        out_r = (1 - shape_weight) * loc_r + shape_weight * match_shape(rot, mask, loc_r, shape_half_widths=shape_half_widths)
    if readout == "blend_shape":
        if use_shape:
            out_f = (1 - shape_weight) * loc_f + shape_weight * match_shape(rot, mask, loc_f, shape_half_widths=shape_half_widths)
    elif readout == "shape":
        out_f = match_shape(rot, mask, loc_f, shape_half_widths=shape_half_widths)
    elif readout == "edge":
        out_f, out_r = loc_f, loc_r
    return out_f, out_r


def _fuse_and_repair(mat_rise, mat_fall, views, pitch, *, use_fusion, use_repair,
                     conflict_px, width_fault_px, width_step_px):
    repair_pct = (0.0, 0.0)
    n_cols = mat_fall.shape[1]
    if use_fusion and len(views) > 1:
        log.info(f"  Fusing {len(views)} frames (confidence-weighted, per-groove seam alignment)...")
        fused = fuse_views(views, n_cols, pitch, conflict_px=conflict_px)
        mat_fall, mat_rise = fused["fall"], fused["rise"]
        dis_f, dis_r = fused["fall_disagree"], fused["rise_disagree"]
        log.info(
            f"    mean views per sample={fused['fall_views']:.2f} | photos disagree >2.5 px: "
            f"rise {100*dis_r.mean():.2f}%, fall {100*dis_f.mean():.2f}%"
        )
    else:
        dis_f = np.zeros(mat_fall.shape, dtype=bool)
        dis_r = np.zeros(mat_rise.shape, dtype=bool)
    views.clear()
    if use_repair:
        log.info("  Repairing tracking glitches...")
        mat_rise, mat_fall, pr, pf = repair_walls(
            mat_rise, mat_fall, dis_r, dis_f, width_fault_px=width_fault_px, width_step_px=width_step_px)
        repair_pct = (pr, pf)
        log.info(f"    rebuilt samples: rise {pr:.2f}%, fall {pf:.2f}%")
    return mat_rise, mat_fall, repair_pct


def _fit_loop_and_validate(mat_rise, mat_fall, frames, loop, cum_dx, cum_dy, pitch, off_grooves):
    last_f = frames[-1]
    rev_len = int(round(float(last_f["ty"]) + cum_dy + float(loop["dy_last_to_first"])))
    v_tx = float(last_f["tx"]) + cum_dx + float(loop["dx_last_to_first"])
    log.info(f"  Fitting loop closure geometry: rev_len={rev_len} px, v_tx={v_tx:+.2f} px")

    log.info("  [FALLING]:")
    dk_f, a_f, b_f, _ = fit_loop_geometry(mat_fall, rev_len, v_tx, pitch)
    filled_f = np.flatnonzero(np.isfinite(mat_fall).sum(axis=0) > 0.5 * mat_fall.shape[0])
    if filled_f.size == 0:
        raise RuntimeError("Falling matrix has no sufficiently covered rows.")
    overlap_f = int(filled_f[-1]) - rev_len
    log.info(f"  Loop overlap (falling): {overlap_f} rows")
    if overlap_f < 800:
        raise RuntimeError(f"Only {overlap_f} rows of loop overlap (falling)")

    diff_rf = mat_rise - mat_fall
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med_offset_rf = float(np.nanmedian(diff_rf))
        width_vals = -diff_rf
        w_p5, w_med, w_p95 = [float(v) for v in np.nanpercentile(width_vals, [5, 50, 95])]
        per_g_width = [round(float(v), 2) if np.isfinite(v) else None for v in np.nanmedian(width_vals, axis=1)]
    log.info(f"  Measured groove width (fall - rise): median={w_med:.2f} px (p5={w_p5:.2f}, p95={w_p95:.2f})")

    rise_ok = False
    overlap_r = 0
    dk_check = None
    try:
        log.info("  [RISING]:")
        dk_check = fit_loop_geometry(mat_rise, rev_len, v_tx, pitch)[0]
        filled_r = np.flatnonzero(np.isfinite(mat_rise).sum(axis=0) > 0.5 * mat_rise.shape[0])
        overlap_r = int(filled_r[-1]) - rev_len if filled_r.size > 0 else 0
        log.info(f"  Loop overlap (rising): {overlap_r} rows")
        if dk_check != dk_f:
            log.warning(f"    [WARN] rising dk={dk_check:+d} differs from falling dk={dk_f:+d}; no stereo output.")
        elif overlap_r < 800:
            log.warning(f"    [WARN] rising loop overlap {overlap_r} < 800 rows; no stereo output.")
        elif not 7.0 <= w_med <= 20.0:
            log.warning(f"    [WARN] groove width {w_med:.2f} px outside [7, 20] px; no stereo output.")
        else:
            rise_ok = True
    except RuntimeError as exc:
        log.warning(f"    [WARN] rising skipped ({exc}); no stereo output.")

    overlap_use = min(overlap_f, overlap_r) if rise_ok else overlap_f
    ov_mid_f = rev_len + overlap_use // 2
    dk_r, a_r, b_r, ov_mid_r = dk_f, a_f, b_f, ov_mid_f

    # A turn that leaves the picture can flicker back for a moment. The splice needs one
    # unbroken stretch, so the turn that is played first ends at its first long hole.
    last = mat_fall.shape[0] - 1
    if dk_f > 0 and last in off_grooves:
        fin = np.flatnonzero(np.isfinite(mat_fall[last]))
        holes = np.flatnonzero(np.diff(fin) > 300)
        if holes.size:
            end = int(fin[holes[0]]) + 1
            mat_fall[last, end:] = np.nan
            mat_rise[last, end:] = np.nan
    if off_grooves:
        log.info(f"  Off the right edge of the picture for part of the revolution: groove(s) {sorted(off_grooves)}")

    return {
        "rev_len": rev_len, "v_tx": v_tx, "rise_ok": rise_ok,
        "med_offset_rf": med_offset_rf, "w_p5": w_p5, "w_med": w_med, "w_p95": w_p95,
        "per_g_width": per_g_width, "dk_f": dk_f, "a_f": a_f, "b_f": b_f, "ov_mid_f": ov_mid_f,
        "dk_r": dk_r, "a_r": a_r, "b_r": b_r, "ov_mid_r": ov_mid_r,
        "dk_check": dk_check, "overlap_f": overlap_f, "overlap_r": overlap_r,
    }


def _save_outputs(layer_cache, reg_name, *, mat_rise, mat_fall, loopvals, params,
                  cum_dx, cum_dy, repair_pct, seam_steps,
                  rise_edge_hits_all, fall_edge_hits_all, last_hits_r, last_hits_f):
    lv = loopvals
    out_npz = layer_cache / "full_matrix.npz"
    TrackingResult(arrays={
        "mat_rise": mat_rise.astype(np.float32),
        "mat_fall": mat_fall.astype(np.float32),
        "rev_len": np.array([lv["rev_len"]], dtype=np.int32),
        "v_tx": np.array([lv["v_tx"]], dtype=np.float64),
        "rise_ok": np.array([lv["rise_ok"]], dtype=bool),
        "median_offset_rf": np.array([lv["med_offset_rf"]], dtype=np.float64),
        "groove_width_px": np.array([lv["w_med"]], dtype=np.float64),
        "groove_width_p5_p95": np.array([lv["w_p5"], lv["w_p95"]], dtype=np.float64),
        "rise_edge_hit_pct": np.array([float(np.mean(rise_edge_hits_all))], dtype=np.float64),
        "fall_edge_hit_pct": np.array([float(np.mean(fall_edge_hits_all))], dtype=np.float64),
        "dk_f": np.array([lv["dk_f"]], dtype=np.int32),
        "a_f": np.array([lv["a_f"]], dtype=np.float64),
        "b_f": np.array([lv["b_f"]], dtype=np.float64),
        "ov_mid_f": np.array([lv["ov_mid_f"]], dtype=np.int32),
        "dk_r": np.array([lv["dk_r"]], dtype=np.int32),
        "a_r": np.array([lv["a_r"]], dtype=np.float64),
        "b_r": np.array([lv["b_r"]], dtype=np.float64),
        "ov_mid_r": np.array([lv["ov_mid_r"]], dtype=np.int32),
    }).save_npz(out_npz)

    report = {
        "layer": layer_cache.name,
        "registration_file": reg_name,
        "params": params,
        "n_grooves": int(mat_fall.shape[0]),
        "rev_len_px": lv["rev_len"],
        "v_tx_px": round(lv["v_tx"], 3),
        "cum_dx_px": round(cum_dx, 3),
        "cum_dy_px": round(cum_dy, 3),
        "loop": {
            "dk_f": lv["dk_f"],
            "dk_r": lv["dk_check"],
            "a_f": round(lv["a_f"], 4),
            "b_f": round(lv["b_f"], 6),
            "ov_mid_abs": lv["ov_mid_f"],
            "overlap_fall_rows": lv["overlap_f"],
            "overlap_rise_rows": lv["overlap_r"],
            "rise_ok": lv["rise_ok"],
        },
        "groove_width_px": {"p5": round(lv["w_p5"], 2), "median": round(lv["w_med"], 2), "p95": round(lv["w_p95"], 2)},
        "mean_edge_hit_pct": {
            "rise": round(float(np.mean(rise_edge_hits_all)), 3),
            "fall": round(float(np.mean(fall_edge_hits_all)), 3),
        },
        "repaired_pct": {"rise": round(repair_pct[0], 3), "fall": round(repair_pct[1], 3)},
        "seam_steps": seam_steps,
        "last_frame_per_groove_edge_hit_rise_pct": [round(float(v), 3) for v in last_hits_r],
        "last_frame_per_groove_edge_hit_fall_pct": [round(float(v), 3) for v in last_hits_f],
        "per_groove_width_median_px": lv["per_g_width"],
    }
    report_path = layer_cache / "tracking_report.json"
    save_json(report_path, report)
    log.info(f"Saved {out_npz} and {report_path}")
    return out_npz


def run_tracking(
    layer: str,
    rise_cap: float = _C.RISE_CAP,
    rise_track_r: int = _C.RISE_TRACK_R,
    pred_alpha: float = 0.20,
    use_rim_cut: bool = True,
    close_w: int = _C.CLOSE_W,
    refine_r_fall: int = 0,
    refine_r_rise: int = 0,
    fall_prep: str = "sqrt",
    dp_radius: int = 7,
    use_fusion: bool = True,
    use_repair: bool = True,
    use_shape: bool = True,
    readout: str = "blend_shape",
    rise_prep: str = "cap",
    hh_frac: float = 0.30,
    conflict_px: float = _C.CONFLICT_PX,
    width_fault_px: float = _C.WIDTH_FAULT_PX,
    width_step_px: float = _C.WIDTH_STEP_PX,
    edge_step_min: float = _C.EDGE_STEP_MIN,
    half_sep: int = _C.DEFAULT_HALF_SEP,
    shape_half_widths: tuple[int, ...] = _C.SHAPE_HALF_WIDTHS,
    shape_weight: float = _C.SHAPE_WEIGHT,
    wall_width: float = _C.WALL_WIDTH,
    fall_wide_r: int = _C.FALL_WIDE_R,
    rise_snap_r: int = _C.RISE_SNAP_R,
    search_radius_frac: float = 0.45,
    min_peak_dist_frac: float = 0.45,
    project: Project | None = None,
) -> Path:
    cache_dir = project.cache_dir if project is not None else Path("cache")
    debug_dir = project.debug_dir if project is not None else Path("debug")
    layer_cache = cache_dir / layer
    hint = str(project.root / "project.toml") if project is not None else ""
    reg_path, frames, pitch, loop, search_r = _load_registration(layer, layer_cache, search_radius_frac, hint)

    log.info(
        f"\n=== DP + multi-view tracking: '{layer}' ({len(frames)} frames, pitch={pitch:.1f} px, "
        f"rise={rise_prep}(cap={rise_cap:.2f}), fall_prep={fall_prep}, readout={readout}(hh={hh_frac:.2f}), dp_radius={dp_radius}, fusion={use_fusion}, repair={use_repair}) ==="
    )
    log.info("  DP solver: %s", "native" if _dp._DP_VITERBI_C is not None
             else "numpy (slower; native library not built)")
    cum_dx, cum_dy = 0.0, 0.0
    mat_rise = None
    mat_fall = None
    widths = None
    views: list[dict] = []
    off_grooves: set[int] = set()
    seam_steps: list[dict] = []
    rise_edge_hits_all: list[float] = []
    fall_edge_hits_all: list[float] = []
    last_hits_r = np.zeros(0)
    last_hits_f = np.zeros(0)

    for i, f in enumerate(frames):
        raw = np.load(resolve_npy_path(f["npy"], project) if project is not None else f["npy"]).astype(np.float32)
        rot, mask = unwrap_frame(raw, f)
        gx_neg, gx_rise, gx_fall = frame_gradients(rot, rise_cap, close_w, rise_prep, fall_prep)
        h, w = rot.shape

        tx_eff = float(f["tx"]) + cum_dx
        ty_eff = float(f["ty"]) + cum_dy

        if i == 0:
            p10, p50, p90 = [float(v) for v in np.percentile(rot[mask > 127], [10, 50, 90])]
            log.info(f"  Frame 0 brightness (masked): p10={p10:.3f}, p50={p50:.3f}, p90={p90:.3f} (rise_cap={rise_cap:.2f})")
            seeds_f = detect_music_grooves_frame0(gx_neg, mask, pitch, use_rim_cut=use_rim_cut,
                                                  min_peak_dist_frac=min_peak_dist_frac)
            if len(seeds_f) == 0:
                raise PipelineError(f"No music grooves detected on frame 0 of '{layer}'.")
            y_seed = h // 2
            init_len = int(loop["virtual_first_ty"] + 12_000)
            mat_rise = np.full((len(seeds_f), init_len), np.nan, dtype=np.float64)
            mat_fall = np.full((len(seeds_f), init_len), np.nan, dtype=np.float64)
            loc_f, conf_f, hit_f = track_fall(
                gx_fall, gx_neg, mask, seeds_f, y_seed, seeds_f,
                search_r=search_r, pred_alpha=pred_alpha, refine_r_fall=refine_r_fall, dp_radius=dp_radius,
                fall_wide_r=fall_wide_r, half_sep=half_sep)
            dx_step, dy_step, lf_m = 0.0, 0.0, 0.0
        else:
            cov_mat = np.isfinite(mat_fall).sum(axis=0) >= max(5, int(0.7 * mat_fall.shape[0]))
            g_lo = max(0, int(np.ceil(ty_eff + h * 0.05)))
            g_hi = min(mat_fall.shape[1], int(np.floor(ty_eff + h * 0.95)))
            cand_g = np.arange(g_lo, g_hi)
            valid_ov = np.empty(0, dtype=int)
            if len(cand_g) > 0:
                loc_y = np.clip(np.round(cand_g - ty_eff).astype(int), 0, h - 1)
                ok_mask = (mask[loc_y] > 127).mean(axis=1) > 0.70
                valid_ov = cand_g[cov_mat[cand_g] & ok_mask]
            if len(valid_ov) < 100:
                raise PipelineError(f"Frame {i} ({f['name']}) has insufficient overlap ({len(valid_ov)} rows).")
            y_glob = int(valid_ov[len(valid_ov) // 2])
            y_seed = int(np.clip(round(y_glob - ty_eff), 20, h - 21))

            def _attempt(tx_now):
                raw_seeds = seeds_from_matrix(mat_fall, y_glob, tx_now, w, pitch, clip=False)
                home = home_from_matrix(mat_fall, int(valid_ov[0]), int(valid_ov[-1]) + 1, tx_now, pitch)
                act = (raw_seeds >= 6.0) & (raw_seeds <= w - 7.0)
                sub, sub_c, sub_h = track_fall(
                    gx_fall, gx_neg, mask, raw_seeds[act], y_seed, home[act],
                    search_r=search_r, pred_alpha=pred_alpha, refine_r_fall=refine_r_fall, dp_radius=dp_radius,
                    fall_wide_r=fall_wide_r, half_sep=half_sep)
                full = np.full((mat_fall.shape[0], h), np.nan)
                full_c = np.zeros((mat_fall.shape[0], h))
                full_h = np.zeros(mat_fall.shape[0])
                full[act], full_c[act], full_h[act] = sub, sub_c, sub_h
                return full, full_c, full_h

            loc_f, conf_f, hit_f = _attempt(tx_eff)
            dk_err, dx_fix = check_seam_groove_shift(mat_fall, loc_f, tx_eff, ty_eff, pitch)
            if dk_err != 0:
                log.info(f"    [SEAM FIX] frame {i:02d} snapped off by dk={dk_err:+d}; shifting tx by {dx_fix:+.1f} px and re-tracking.")
                cum_dx += dx_fix
                tx_eff += dx_fix
                loc_f, conf_f, hit_f = _attempt(tx_eff)

            dxs_f, lags_f = estimate_seam_shifts(mat_fall, loc_f, tx_eff, ty_eff)
            dx_step = float(np.clip(np.median(dxs_f), -0.45 * pitch, 0.45 * pitch)) if len(dxs_f) >= 10 else 0.0
            lf_m = float(np.median(lags_f)) if len(lags_f) >= 10 else 0.0
            dy_step = float(np.clip(lf_m, -30.0, 30.0))
            cum_dx += dx_step
            cum_dy += dy_step
            tx_eff += dx_step
            ty_eff += dy_step

        # rising wall: searched only where a real groove of plausible width can put it
        widths = measure_widths(gx_rise, loc_f, widths, wall_width=wall_width)
        guide_r = smooth_path(loc_f, 41) - widths[:, None]
        guide_r[~np.isfinite(loc_f).any(axis=1)] = np.nan
        guide_r[(guide_r < 3).mean(axis=1) > 0.5] = np.nan
        loc_r, conf_r, hit_r = dp_refine(
            gx_rise, mask, guide_r, radius=dp_radius, partner=loc_f, width=widths, half_sep=half_sep
        )

        _, lags_r = estimate_seam_shifts(mat_rise, loc_r, tx_eff, ty_eff)
        lr_m = float(np.median(lags_r)) if len(lags_r) >= 10 else 0.0

        act_f = np.isfinite(loc_f).any(axis=1)
        eh_r = 100.0 * float(hit_r[act_f].mean()) if act_f.any() else 0.0
        eh_f = 100.0 * float(hit_f[act_f].mean()) if act_f.any() else 0.0
        last_hits_r, last_hits_f = 100.0 * hit_r, 100.0 * hit_f
        rise_edge_hits_all.append(eh_r)
        fall_edge_hits_all.append(eh_f)
        seam_steps.append({
            "idx": i,
            "name": f["name"],
            "y_seed": y_seed,
            "dx_step": round(dx_step, 4),
            "dy_step": round(dy_step, 4),
            "lr_med": round(lr_m, 3),
            "lf_med": round(lf_m, 3),
            "edge_hit_rise_pct": round(eh_r, 3),
            "edge_hit_fall_pct": round(eh_f, 3),
            "weak_rise_pct": round(100.0 * float((conf_r[act_f] < 0.2).mean()), 3),
            "weak_fall_pct": round(100.0 * float((conf_f[act_f] < 0.2).mean()), 3),
        })
        # Edge tracks (loc_*) keep steering seeding; audio uses shape-matched tracks.
        out_f, out_r = _shape_readout(rot, mask, loc_f, loc_r,
                                      readout=readout, use_shape=use_shape,
                                      shape_weight=shape_weight, shape_half_widths=shape_half_widths)
        gone = off_picture(rot, mask, loc_f, pitch, edge_step_min=edge_step_min)
        if gone.any():
            off_grooves.update(int(g) for g in np.flatnonzero(gone.any(axis=1)))
            loc_f, loc_r, out_f, out_r = (np.where(gone, np.nan, a) for a in (loc_f, loc_r, out_f, out_r))
        views.append({
            "tx": tx_eff, "ty": ty_eff,
            "f": out_f.astype(np.float32), "cf": conf_f.astype(np.float32),
            "r": out_r.astype(np.float32), "cr": conf_r.astype(np.float32),
        })

        mat_rise = write_matrix_frame(mat_rise, loc_r, tx_eff, ty_eff, fade_hw=80)
        mat_fall = write_matrix_frame(mat_fall, loc_f, tx_eff, ty_eff, fade_hw=80)
        log.debug(
            f"  [{i+1:02d}/{len(frames)}] {f['name']} | dx={dx_step:+.2f} dy={dy_step:+.2f} "
            f"(lr={lr_m:+.1f} lf={lf_m:+.1f}) | width={np.median(widths):.1f} | edgeHit r={eh_r:.2f}% f={eh_f:.2f}%"
        )

        if i in (0, len(frames) - 1):
            debug_dir.mkdir(parents=True, exist_ok=True)
            save_overlay(
                debug_dir / f"{layer}_full_frame{i:02d}.png",
                rot, loc_r, loc_f,
                f"{layer} frame {i:02d} ({f['name']}) | cyan=rise, orange=fall",
            )

    mat_rise, mat_fall, repair_pct = _fuse_and_repair(
        mat_rise, mat_fall, views, pitch,
        use_fusion=use_fusion, use_repair=use_repair,
        conflict_px=conflict_px, width_fault_px=width_fault_px, width_step_px=width_step_px)

    lv = _fit_loop_and_validate(mat_rise, mat_fall, frames, loop, cum_dx, cum_dy, pitch, off_grooves)

    params = {
        "rise_cap": rise_cap,
        "close_w": close_w,
        "refine_r_rise": refine_r_rise,
        "refine_r_fall": refine_r_fall,
        "wall_width": wall_width,
        "rise_snap_r": rise_snap_r,
        "rise_track_r": rise_track_r,
        "fall_prep": fall_prep,
        "half_sep": half_sep,
        "search_r": search_r,
        "pred_alpha": pred_alpha,
        "use_rim_cut": use_rim_cut,
        "dp_radius": dp_radius,
        "fusion": use_fusion,
        "repair": use_repair,
        "shape_match": use_shape and use_fusion,
        "readout": readout,
        "rise_prep": rise_prep,
        "hh_frac": hh_frac,
    }
    return _save_outputs(
        layer_cache, reg_path.name,
        mat_rise=mat_rise, mat_fall=mat_fall, loopvals=lv, params=params,
        cum_dx=cum_dx, cum_dy=cum_dy, repair_pct=repair_pct, seam_steps=seam_steps,
        rise_edge_hits_all=rise_edge_hits_all, fall_edge_hits_all=fall_edge_hits_all,
        last_hits_r=last_hits_r, last_hits_f=last_hits_f)
