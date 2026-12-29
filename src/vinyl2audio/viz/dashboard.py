from __future__ import annotations

import argparse
import html
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless-safe fast PNG rendering
import matplotlib.pyplot as plt
import numpy as np
import cv2
from scipy import signal
import soundfile as sf

from vinyl2audio import legacy_config as config
from vinyl2audio.imaging.unwrap import unwrap_frame
from vinyl2audio.io import PipelineError, load_json, load_registration_global
from vinyl2audio.tracking import constants as _C
from vinyl2audio.tracking.edges import compute_rise_image, compute_sobel_x_clean, track_fixed_noncrossing
from vinyl2audio.tracking.run import frame_gradients
from vinyl2audio.tracking.seeds import detect_music_grooves_frame0
from vinyl2audio.audio.declick import declick, decrackle
from vinyl2audio.audio.filters import differentiate, make_riaa_sos
from vinyl2audio.audio.splice import splice_full_spiral
from vinyl2audio.dsp_utils import find_subpixel_lag, find_subpixel_lag_and_corr
from vinyl2audio.qa.metrics import band_snr_db_cross
from vinyl2audio.settings import Project, default_project_path, load_project, resolve_npy_path

_PROJECT: Project | None = None


# --- Helpers ------------------------------------------------------------------

import logging

log = logging.getLogger(__name__)


def _resolve_npy(raw: str) -> Path:
    if _PROJECT is not None:
        return resolve_npy_path(raw, _PROJECT)
    p = Path(raw)
    if p.exists():
        return p
    if not p.is_absolute():
        for base in (config.CACHE_DIR.parent, config.CACHE_DIR):
            cand = base / p
            if cand.exists():
                return cand
    if config.CACHE_DIR.is_dir():
        hits = sorted(config.CACHE_DIR.glob(f"*/frames/{p.name}"))
        if hits:
            return hits[0]
    return p


def _ensure_viz_dir() -> Path:
    viz_dir = config.DEBUG_DIR / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)
    return viz_dir


def _load_layer_state(layer: str) -> tuple[dict, dict | None, dict | None, dict]:
    """Load registration_global.json, optional tracking_report.json, meta.json, full_matrix.npz."""
    cache = config.CACHE_DIR / layer
    reg_path, reg = load_registration_global(cache)
    tr_path = cache / "tracking_report.json"
    tr = load_json(tr_path) if tr_path.exists() else None
    meta_path = cache / "meta.json"
    meta = load_json(meta_path) if meta_path.exists() else None
    npz_path = cache / "full_matrix.npz"
    if not npz_path.exists():
        raise PipelineError(f"Missing {npz_path}; run `vinyl2audio track <project.toml> --layer {layer}` first.")
    with np.load(npz_path) as d:
        data = {k: d[k] for k in d.files}
    return reg, tr, meta, data


def _frame_effective_shifts(reg: dict, tr: dict | None) -> list[tuple[float, float]]:
    """Return exact (tx_eff, ty_eff) for every frame, including cumulative tracking seam steps."""
    frames = reg["frames"]
    steps = tr.get("seam_steps", []) if tr else []
    reg_name = reg.get("_reg_path_name", "registration_global.json")
    same_reg = tr is not None and tr.get("registration_file", reg_name) == reg_name
    matched = (
        same_reg
        and len(steps) == len(frames)
        and all(s.get("name") == f.get("name") for s, f in zip(steps, frames))
    )
    if tr is not None and steps and not matched:
        log.warning("Skipping stale/mismatched seam_steps in tracking_report.json")
    cum_dx, cum_dy = 0.0, 0.0
    out: list[tuple[float, float]] = []
    for i, f in enumerate(frames):
        if matched:
            cum_dx += float(steps[i].get("dx_step", 0.0))
            cum_dy += float(steps[i].get("dy_step", 0.0))
        out.append((float(f["tx"]) + cum_dx, float(f["ty"]) + cum_dy))
    return out


def _segment_starts(reg: dict, max_jump_px: float = 0.0) -> list[int]:
    """Infer camera-pose segment boundaries from frame dy/angle jumps or metadata."""
    frames = reg["frames"]
    if len(frames) < 3:
        return []
    if "cy" not in frames[0]:
        return []
    cys = [float(f["cy"]) for f in frames]
    return [i for i in range(1, len(cys)) if abs(cys[i] - cys[i - 1]) > max(1.0, max_jump_px)]


def _flatfield_clip_thresh(meta: dict | None) -> float:
    if meta and "preprocess_params" in meta:
        c = meta["preprocess_params"].get("flatfield_clip")
        return float(c) - 0.01 if c is not None else 1e9
    return 2.49  # legacy default clip


def _flag_track_hits(loc: np.ndarray, y_seed: int, track_r: int, pred_alpha: float) -> np.ndarray:
    """Boolean mask (K, H) marking rows where track hit the +/-track_r search boundary."""
    k, h = loc.shape
    hits = np.zeros((k, h), dtype=bool)
    if k == 0 or track_r <= 0:
        return hits

    def _pass(ys_iter, init: np.ndarray) -> None:
        xp = init.copy()
        for y in ys_iter:
            xc = loc[:, y]
            ok = np.isfinite(xc) & np.isfinite(xp)
            hits[:, y] |= ok & (np.abs(xc - np.round(xp)) >= track_r - 0.5)
            xn = np.where(ok, xc, xp)
            xp = (1.0 - pred_alpha) * xp + pred_alpha * xn

    s0 = np.where(np.isfinite(loc[:, y_seed]), loc[:, y_seed], np.nan)
    _pass(range(y_seed, h), s0)
    if y_seed > 0:
        _pass(range(y_seed - 1, -1, -1), s0)
    return hits


def _splice_with_map(
    mat: np.ndarray,
    rev_len: int,
    dk: int,
    a_lag: float,
    b_lag: float,
    ov_mid_abs: int,
    fs_native: float,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """
    Run splice_full_spiral AND return exact pre-reversal sample->(groove, y_global) segments:
      [(s_start, s_end, groove_idx, y_global_at_s_start), ...]
    """
    raw, used = splice_full_spiral(mat, rev_len, dk, a_lag, b_lag, ov_mid_abs, fs_native)
    if dk == 0:
        return raw, [(0, len(raw), used[0], 0)]

    fade = max(64, int(fs_native * 0.0025))
    ov_half = fade // 2
    segs_map: list[tuple[int, int, int, int]] = []
    total_len = 0
    tail_after_mid = 0
    prev_entry: tuple[int, int, int] | None = None  # (s_start, gi, y_start)

    for idx, gi in enumerate(used):
        is_last = idx == len(used) - 1
        fin = np.where(np.isfinite(mat[gi]))[0]
        r0, r1 = int(fin[0]), int(fin[-1])
        row_len = r1 - r0 + 1
        cut_end = int(round(ov_mid_abs - r0))

        if idx == 0:
            cur_end = min(row_len, cut_end + ov_half)
            total_len = cur_end
            tail_after_mid = cur_end - cut_end
            prev_entry = (0, gi, r0)
            continue

        lag_prev = a_lag + b_lag * used[idx - 1]
        c_anchor = int(round(ov_mid_abs - (r0 + rev_len) - lag_prev))
        s_anchor = total_len - tail_after_mid
        assert prev_entry is not None
        segs_map.append((prev_entry[0], s_anchor, prev_entry[1], prev_entry[2]))

        if is_last:
            cur_end = min(row_len, max(c_anchor, cut_end + ov_half))
        else:
            cur_end = min(row_len, cut_end + ov_half)
        total_len = s_anchor + (cur_end - c_anchor)
        tail_after_mid = cur_end - cut_end
        prev_entry = (s_anchor, gi, r0 + c_anchor)

    if prev_entry is not None:
        segs_map.append((prev_entry[0], total_len, prev_entry[1], prev_entry[2]))

    if total_len != len(raw):
        raise RuntimeError(f"Splice map length mismatch: map={total_len} vs raw={len(raw)}")
    return raw, segs_map


def _lookup_groove_y(segs_map: list[tuple[int, int, int, int]], s_pre: int) -> tuple[int, int]:
    for s0, s1, gi, y0 in segs_map:
        if s0 <= s_pre < s1:
            return gi, y0 + (s_pre - s0)
    s0, s1, gi, y0 = segs_map[-1]
    return gi, y0 + max(0, min(s1 - s0 - 1, s_pre - s0))


# --- 1. Dashboard & Full-Disc Groove Map --------------------------------------

def cmd_dashboard(layer: str) -> list[Path]:
    out_dir = _ensure_viz_dir()
    reg, tr, _, d = _load_layer_state(layer)
    mat_rise = d["mat_rise"].astype(np.float64)
    mat_fall = d["mat_fall"].astype(np.float64)
    rev_len = int(d["rev_len"][0])
    v_tx = float(d["v_tx"][0])
    dk_f = int(d["dk_f"][0])
    a_f, b_f = float(d["a_f"][0]), float(d["b_f"][0])
    rise_ok = bool(d["rise_ok"][0]) if "rise_ok" in d else True
    k_grooves, n_cols = mat_fall.shape
    seg_starts = _segment_starts(reg)
    saved: list[Path] = []

    # --- Figure A: 2x3 diagnostic dashboard ---
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(f"{layer}: tracking, seam drift & loop diagnostics ({k_grooves} grooves, rev_len={rev_len} px, rise_ok={rise_ok})")

    if tr and tr.get("seam_steps"):
        steps = tr["seam_steps"]
        f_idx = np.array([s["idx"] for s in steps])
        dxs = np.array([s["dx_step"] for s in steps])
        dys = np.array([s["dy_step"] for s in steps])
        eh_r = np.array([s["edge_hit_rise_pct"] for s in steps])
        eh_f = np.array([s["edge_hit_fall_pct"] for s in steps])

        ax = axes[0, 0]
        ax.plot(f_idx, dxs, "-o", ms=3, lw=1.2, label="dx_step (px)")
        ax.plot(f_idx, dys, "-s", ms=3, lw=1.2, label="dy_step (px)")
        ax.axhline(0, color="gray", lw=0.7)
        for ss in seg_starts:
            ax.axvline(ss, color="red", ls="--", lw=0.8, alpha=0.7)
        ax.set_title("Residual seam correction per frame")
        ax.set_xlabel("Frame index (red dashed = pose segment)")
        ax.set_ylabel("px")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

        ax = axes[0, 1]
        ax.plot(f_idx, np.cumsum(dxs), "-o", ms=3, lw=1.3, label="cum_dx (px)")
        ax.plot(f_idx, np.cumsum(dys), "-s", ms=3, lw=1.3, label="cum_dy (px)")
        for ss in seg_starts:
            ax.axvline(ss, color="red", ls="--", lw=0.8, alpha=0.7)
        ax.set_title(f"Cumulative drift (v_tx={v_tx:+.1f} px)")
        ax.set_xlabel("Frame index")
        ax.set_ylabel("px")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

        ax = axes[0, 2]
        ax.plot(f_idx, eh_r, "-o", ms=3, lw=1.2, color="tab:cyan", label="rise edge-hit %")
        ax.plot(f_idx, eh_f, "-s", ms=3, lw=1.2, color="tab:orange", label="fall edge-hit %")
        for ss in seg_starts:
            ax.axvline(ss, color="red", ls="--", lw=0.8, alpha=0.7)
        ax.set_title("Search-window clipping per frame")
        ax.set_xlabel("Frame index")
        ax.set_ylabel("% of tracked rows at +/-track_r")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    else:
        for ax in (axes[0, 0], axes[0, 1], axes[0, 2]):
            ax.text(0.5, 0.5, "Run `vinyl2audio track <project.toml>`\nto populate tracking_report.json",
                    ha="center", va="center", transform=ax.transAxes, fontsize=9)
            ax.axis("off")

    # Edge hits vs groove index (chorus vs verse vs rim)
    ax = axes[1, 0]
    if tr and tr.get("last_frame_per_groove_edge_hit_fall_pct"):
        pg_f = tr["last_frame_per_groove_edge_hit_fall_pct"]
        pg_r = tr["last_frame_per_groove_edge_hit_rise_pct"]
        ax.plot(np.arange(len(pg_r)), pg_r, lw=1.1, color="tab:cyan", label="rise (last frame)")
        ax.plot(np.arange(len(pg_f)), pg_f, lw=1.1, color="tab:orange", label="fall (last frame)")
        ax.set_ylabel("% of rows hitting window edge")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No per-groove edge-hit stats yet", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Window-edge hits vs groove (0=inner/loud, max=outer)")
    ax.set_xlabel("Groove index k")
    ax.grid(alpha=0.25)

    # Groove width (fall - rise) vs groove index
    ax = axes[1, 1]
    widths = mat_fall - mat_rise
    with np.errstate(all="ignore"):
        w_med = np.nanmedian(widths, axis=1)
        w_p5 = np.nanpercentile(widths, 5, axis=1)
        w_p95 = np.nanpercentile(widths, 95, axis=1)
    ks_all = np.arange(k_grooves)
    ax.fill_between(ks_all, w_p5, w_p95, color="tab:blue", alpha=0.2, label="p5..p95")
    ax.plot(ks_all, w_med, color="tab:blue", lw=1.3, label="median width")
    ax.axhline(_C.WALL_WIDTH, color="green", ls="--", lw=0.9, label=f"expected ({_C.WALL_WIDTH:.0f} px)")
    ax.axhline(7.0, color="red", ls=":", lw=0.9, label="false inner step (<7 px)")
    ax.set_ylim(0, max(24.0, float(np.nanpercentile(w_p95, 95)) + 2.0) if np.any(np.isfinite(w_p95)) else 24.0)
    ax.set_title("Groove width (fall - rise) vs groove")
    ax.set_xlabel("Groove index k")
    ax.set_ylabel("px")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Loop-closure lag(k) vs k
    ax = axes[1, 2]
    ov0 = max(0, rev_len)
    ov1 = min(n_cols, rev_len + 6500)
    ks_l, lags_l = [], []
    if ov1 - ov0 >= 300:
        for i in range(k_grooves):
            j = i + dk_f
            if not (0 <= j < k_grooves):
                continue
            a = mat_fall[i, ov0:ov1]
            b = mat_fall[j, ov0 - rev_len : ov1 - rev_len] + v_tx
            m = np.isfinite(a) & np.isfinite(b)
            if m.sum() >= 300:
                lag = find_subpixel_lag(a, b, max_lag=45)
                if abs(lag) < 44.0:
                    ks_l.append(i)
                    lags_l.append(lag)
    if ks_l:
        ka, la = np.array(ks_l), np.array(lags_l)
        ax.scatter(ka, la, s=16, alpha=0.8, label="measured lag")
        ax.plot(ka, a_f + b_f * ka, color="red", lw=1.4, label=f"fit: {a_f:+.2f} {b_f:+.4f}*k")
        rms = float(np.sqrt(np.mean((la - (a_f + b_f * ka)) ** 2)))
        ax.set_title(f"Loop lag(k) (dk={dk_f:+d}, RMS={rms:.2f} px)")
        ax.legend(fontsize=8)
    else:
        ax.set_title("Loop lag(k) unavailable")
    ax.set_xlabel("Groove index k")
    ax.set_ylabel("lag (px)")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    p_dash = out_dir / f"{layer}_dashboard.png"
    fig.savefig(p_dash, dpi=140)
    plt.close(fig)
    saved.append(p_dash)
    log.info(f"Saved {p_dash}")

    # --- Figure B: Full-disc (groove x angle) health heatmap ---
    n_bins = 720  # 0.5 deg per column
    edges = np.linspace(0, rev_len, n_bins + 1, dtype=int)
    w_map = np.full((k_grooves, n_bins), np.nan, dtype=np.float32)
    rf_map = np.full((k_grooves, n_bins), np.nan, dtype=np.float32)
    rr_map = np.full((k_grooves, n_bins), np.nan, dtype=np.float32)

    d2_f = np.full((k_grooves, rev_len), np.nan, dtype=np.float32)
    d2_r = np.full((k_grooves, rev_len), np.nan, dtype=np.float32)
    lim = min(rev_len, n_cols)
    if lim > 4:
        d2_f[:, 1 : lim - 1] = np.abs(np.diff(mat_fall[:, :lim], n=2, axis=1))
        d2_r[:, 1 : lim - 1] = np.abs(np.diff(mat_rise[:, :lim], n=2, axis=1))

    w_rev = (mat_fall[:, :rev_len] - mat_rise[:, :rev_len]).astype(np.float32)
    with np.errstate(all="ignore"):
        for bi in range(n_bins):
            s0, s1 = int(edges[bi]), int(edges[bi + 1])
            if s1 <= s0:
                continue
            w_map[:, bi] = np.nanmedian(w_rev[:, s0:s1], axis=1)
            rf_map[:, bi] = 20.0 * np.log10(np.maximum(np.nanpercentile(d2_f[:, s0:s1], 95, axis=1), 1e-4))
            rr_map[:, bi] = 20.0 * np.log10(np.maximum(np.nanpercentile(d2_r[:, s0:s1], 95, axis=1), 1e-4))

    shifts = _frame_effective_shifts(reg, tr)
    seam_degs = [360.0 * (ty / rev_len) for _, ty in shifts if 0.0 <= ty < rev_len]

    fig, axes = plt.subplots(3, 1, figsize=(16, 11), sharex=True)
    fig.suptitle(f"{layer}: full-revolution groove health map (0=inner/chorus, {k_grooves-1}=outer/lead-in; dashed = frame starts)")

    im0 = axes[0].imshow(w_map, aspect="auto", origin="lower", extent=[0, 360, 0, k_grooves],
                         cmap="coolwarm", vmin=3.0, vmax=19.0)
    axes[0].set_title("Groove width (fall - rise, px): blue <7 px = false inner step, red >17 px = jump")
    axes[0].set_ylabel("Groove k")
    fig.colorbar(im0, ax=axes[0], label="px")

    r_lo = float(np.nanpercentile(np.concatenate([rf_map.ravel(), rr_map.ravel()]), 5))
    r_hi = float(np.nanpercentile(np.concatenate([rf_map.ravel(), rr_map.ravel()]), 99))
    im1 = axes[1].imshow(rf_map, aspect="auto", origin="lower", extent=[0, 360, 0, k_grooves],
                         cmap="magma", vmin=r_lo, vmax=r_hi)
    axes[1].set_title("Falling wall HF roughness (95th pct |d²x/dy²|, dB) — diagonal = scratch, vertical = frame/light")
    axes[1].set_ylabel("Groove k")
    fig.colorbar(im1, ax=axes[1], label="dB re 1 px")

    im2 = axes[2].imshow(rr_map, aspect="auto", origin="lower", extent=[0, 360, 0, k_grooves],
                         cmap="magma", vmin=r_lo, vmax=r_hi)
    axes[2].set_title("Rising wall HF roughness (95th pct |d²x/dy²|, dB)")
    axes[2].set_ylabel("Groove k")
    axes[2].set_xlabel("Revolution angle (deg)")
    fig.colorbar(im2, ax=axes[2], label="dB re 1 px")

    for ax in axes:
        for deg in seam_degs:
            ax.axvline(deg, color="white", ls="--", lw=0.35, alpha=0.35)

    fig.tight_layout()
    p_map = out_dir / f"{layer}_groove_map.png"
    fig.savefig(p_map, dpi=140)
    plt.close(fig)
    saved.append(p_map)
    log.info(f"Saved {p_map}")
    return saved


# --- 2. Zoomed Micro-Inspector (RISE_CAP, clipping, cross-section) ------------

def _parse_slice(text: str, limit: int) -> tuple[int, int]:
    a, b = (int(v) for v in text.split(":"))
    return max(0, a), min(limit, b)


def cmd_zoom(layer: str, frame_idx: int, x_range: str | None, y_range: str | None) -> list[Path]:
    out_dir = _ensure_viz_dir()
    reg, tr, meta, _ = _load_layer_state(layer)
    frames = reg["frames"]
    f = frames[frame_idx]
    pitch = float(reg["median_pitch_px"])
    params = (tr or {}).get("params", {})
    rise_cap = float(params.get("rise_cap", _C.RISE_CAP))
    rise_prep = str(params.get("rise_prep", "cap"))
    fall_prep = str(params.get("fall_prep", "sqrt"))
    rise_track_r = int(params.get("rise_track_r", _C.RISE_TRACK_R))
    search_r = int(params.get("search_r", max(10, min(14, int(round(pitch * config.SEARCH_RADIUS_FRAC))))))
    pred_alpha = float(params.get("pred_alpha", 0.20))
    close_w = int(params.get("close_w", _C.CLOSE_W))
    refine_r_fall = int(params.get("refine_r_fall", 0))
    refine_r_rise = int(params.get("refine_r_rise", 0))
    use_rim_cut = bool(params.get("use_rim_cut", True))
    clip_thr = _flatfield_clip_thresh(meta)

    raw = np.load(_resolve_npy(f["npy"])).astype(np.float32)
    rot, mask = unwrap_frame(raw, f)
    gx_pos = compute_sobel_x_clean(rot)
    gx_neg, gx_rise, gx_fall_c = frame_gradients(rot, rise_cap, close_w, rise_prep, fall_prep)
    h, w = rot.shape

    y_seed = h // 2
    seeds_f = detect_music_grooves_frame0(gx_neg, mask, pitch, use_rim_cut=use_rim_cut)
    seeds_r = np.clip(seeds_f - _C.WALL_WIDTH, 2.0, w - 3.0)
    loc_r = track_fixed_noncrossing(gx_rise, mask, seeds_r, y_seed, _C.RISE_SNAP_R, rise_track_r, pred_alpha=pred_alpha,
                                       refine_grad=gx_pos if refine_r_rise > 0 else None, refine_r=refine_r_rise)
    loc_f = track_fixed_noncrossing(gx_fall_c, mask, seeds_f, y_seed, search_r, pred_alpha=pred_alpha,
                                       refine_grad=gx_neg if refine_r_fall > 0 else None, refine_r=refine_r_fall)
    hits_r = _flag_track_hits(loc_r, y_seed, rise_track_r, pred_alpha)
    hits_f = _flag_track_hits(loc_f, y_seed, search_r, pred_alpha)

    y0, y1 = _parse_slice(y_range, h) if y_range else (max(0, h // 2 - 250), min(h, h // 2 + 250))
    if x_range:
        regions = [_parse_slice(x_range, w)]
    else:
        x_end = int(min(w, seeds_f[-1] + 180)) if len(seeds_f) else w
        x_mid = x_end // 2
        regions = [
            (0, min(w, 420)),
            (max(0, x_mid - 210), min(w, x_mid + 210)),
            (max(0, x_end - 420), x_end),
        ]

    saved: list[Path] = []
    for x0, x1 in regions:
        patch = rot[y0:y1, x0:x1]
        patch_cap = compute_rise_image(patch, rise_cap, 1, prep=rise_prep)
        vis = np.clip((patch - 0.1) / 0.85, 0, 1)
        vis_cap = np.clip((patch_cap - 0.1) / max(rise_cap - 0.05, 0.1), 0, 1)
        clipped = (patch >= clip_thr) & (mask[y0:y1, x0:x1] > 127)

        # Highlight clipped pixels in translucent yellow
        vis_rgb = np.stack([vis, vis, vis], axis=-1)
        vis_rgb[clipped] = 0.5 * vis_rgb[clipped] + 0.5 * np.array([1.0, 1.0, 0.0])

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(
            f"{layer} frame {frame_idx:02d} ({f['name']}) zoom x=[{x0}:{x1}], y=[{y0}:{y1}] | "
            f"rise_cap={rise_cap:.2f}, clip_thr={clip_thr:.2f} ({100*clipped.mean():.1f}% clipped), "
            f"red dots = +/-track_r hits"
        )
        ys_loc = np.arange(y1 - y0)

        def _overlay_tracks(ax, show_hits: bool = True) -> None:
            for i in range(len(seeds_f)):
                xr = loc_r[i, y0:y1]
                xf = loc_f[i, y0:y1]
                mr = (xr >= x0) & (xr < x1)
                mf = (xf >= x0) & (xf < x1)
                if np.any(mr):
                    ax.plot(xr[mr] - x0, ys_loc[mr], color="cyan", lw=0.9, alpha=0.9)
                    if show_hits:
                        hm = mr & hits_r[i, y0:y1]
                        if np.any(hm):
                            ax.scatter(xr[hm] - x0, ys_loc[hm], color="red", s=6, zorder=5)
                if np.any(mf):
                    ax.plot(xf[mf] - x0, ys_loc[mf], color="orange", lw=0.9, alpha=0.9)
                    if show_hits:
                        hm = mf & hits_f[i, y0:y1]
                        if np.any(hm):
                            ax.scatter(xf[hm] - x0, ys_loc[hm], color="red", s=6, zorder=5)

        axes[0, 0].imshow(vis_rgb, origin="upper")
        _overlay_tracks(axes[0, 0], True)
        axes[0, 0].set_title("Uncapped image (yellow = clipped flatfield pixels)")
        axes[0, 0].set_xlabel(f"x - {x0} (px)")
        axes[0, 0].set_ylabel(f"y - {y0} (px)")

        axes[0, 1].imshow(vis_cap, cmap="gray", origin="upper")
        _overlay_tracks(axes[0, 1], False)
        axes[0, 1].set_title(f"Capped at {rise_cap:.2f} (what rising tracker sees)")
        axes[0, 1].set_xlabel(f"x - {x0} (px)")

        # Bottom-left: 15-row mean cross-section + Sobel gradients
        ym = (y0 + y1) // 2
        ya, yb = max(0, ym - 7), min(h, ym + 8)
        xs_px = np.arange(x0, x1)
        prof = rot[ya:yb, x0:x1].mean(axis=0)
        gf_p = gx_neg[ya:yb, x0:x1].mean(axis=0)
        gr_p = gx_rise[ya:yb, x0:x1].mean(axis=0)

        ax_p = axes[1, 0]
        ax_p.plot(xs_px, prof, color="black", lw=1.3, label="brightness (15-row mean)")
        ax_p.axhline(rise_cap, color="tab:cyan", ls="--", lw=1.0, label=f"RISE_CAP={rise_cap:.2f}")
        ax_p.set_ylabel("flat-field brightness")
        ax_p.set_xlabel("x (px)")
        ax_p.set_title(f"Cross-section at y={ym} with detected walls & gradients")

        ax_g = ax_p.twinx()
        ax_g.plot(xs_px, gr_p, color="cyan", lw=0.9, alpha=0.85, label="gx_rise (+)")
        ax_g.plot(xs_px, gf_p, color="orange", lw=0.9, alpha=0.85, label="gx_neg (fall)")
        ax_g.set_ylabel("Sobel gradient")
        for i in range(len(seeds_f)):
            xr_m = float(loc_r[i, ym])
            xf_m = float(loc_f[i, ym])
            if x0 <= xr_m < x1:
                ax_p.axvline(xr_m, color="cyan", lw=0.8, alpha=0.7)
            if x0 <= xf_m < x1:
                ax_p.axvline(xf_m, color="orange", lw=0.8, alpha=0.7)
        h1, l1 = ax_p.get_legend_handles_labels()
        h2, l2 = ax_g.get_legend_handles_labels()
        ax_p.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
        ax_p.grid(alpha=0.2)

        # Bottom-right: super-zoom on ~3 grooves around region center
        xm_c = (x0 + x1) // 2
        zx0, zx1 = max(x0, xm_c - 50), min(x1, xm_c + 50)
        zy0, zy1 = max(y0, ym - 120), min(y1, ym + 120)
        z_vis = np.clip((rot[zy0:zy1, zx0:zx1] - 0.1) / 0.85, 0, 1)
        axes[1, 1].imshow(z_vis, cmap="gray", origin="upper", interpolation="nearest",
                          extent=[zx0, zx1, zy1, zy0])
        widths_in_box = []
        for i in range(len(seeds_f)):
            xr = loc_r[i, zy0:zy1]
            xf = loc_f[i, zy0:zy1]
            if np.any((xr >= zx0) & (xr < zx1)):
                axes[1, 1].plot(xr, np.arange(zy0, zy1), color="cyan", lw=1.1)
                if np.any((xf >= zx0) & (xf < zx1)):
                    widths_in_box.append(float(np.nanmedian(xf - xr)))
            if np.any((xf >= zx0) & (xf < zx1)):
                axes[1, 1].plot(xf, np.arange(zy0, zy1), color="orange", lw=1.1)
        w_txt = f"med width={np.median(widths_in_box):.1f} px" if widths_in_box else "no paired groove"
        axes[1, 1].set_title(f"Pixel-level zoom ({w_txt})")
        axes[1, 1].set_xlabel("x (px)")
        axes[1, 1].set_ylabel("y (px)")

        fig.tight_layout()
        p_out = out_dir / f"{layer}_zoom_f{frame_idx:02d}_x{x0}-{x1}.png"
        fig.savefig(p_out, dpi=140)
        plt.close(fig)
        saved.append(p_out)
        log.info(f"Saved {p_out}")
    return saved


# --- 3. Overlap Repeatability & Fringe Inspector ------------------------------

def cmd_overlap(layer: str, pair_idx: int) -> list[Path]:
    out_dir = _ensure_viz_dir()
    reg, tr, _, _ = _load_layer_state(layer)
    frames = reg["frames"]
    fa, fb = frames[pair_idx], frames[pair_idx + 1]
    pitch = float(reg["median_pitch_px"])
    params = (tr or {}).get("params", {})
    search_r = int(params.get("search_r", max(10, min(14, int(round(pitch * config.SEARCH_RADIUS_FRAC))))))
    use_rim_cut = bool(params.get("use_rim_cut", True))
    fs_native = float(reg["loop_closure"]["rev_length_px"]) / (60.0 / config.RPM)

    ra, ma = unwrap_frame(np.load(_resolve_npy(fa["npy"])).astype(np.float32), fa)
    rb, mb = unwrap_frame(np.load(_resolve_npy(fb["npy"])).astype(np.float32), fb)
    fall_prep = str(params.get("fall_prep", "sqrt"))
    gx_neg_a, _, ga = frame_gradients(ra, _C.RISE_CAP, _C.CLOSE_W, "cap", fall_prep)
    _, _, gb = frame_gradients(rb, _C.RISE_CAP, _C.CLOSE_W, "cap", fall_prep)

    seeds = detect_music_grooves_frame0(gx_neg_a, ma, pitch, use_rim_cut=use_rim_cut)
    la = track_fixed_noncrossing(ga, ma, seeds, ra.shape[0] // 2, search_r)
    ty_rel = float(fb["ty"] - fa["ty"])
    tx_rel = float(fb["tx"] - fa["tx"])

    ov0 = max(0, int(np.ceil(ty_rel + 150)))
    ov1 = min(ra.shape[0], int(np.floor(ty_rel + rb.shape[0] - 150)))
    if ov1 - ov0 < 600:
        raise RuntimeError(f"Overlap too small ({ov1 - ov0} rows) for pair {pair_idx}")
    ym_a = (ov0 + ov1) // 2
    y_seed_b = int(round(ym_a - ty_rel))

    ok_seed = np.isfinite(la[:, ym_a])
    la_ok = la[ok_seed]
    seeds_b = np.clip(la_ok[:, ym_a] - tx_rel, 2.0, rb.shape[1] - 3.0)
    lb = track_fixed_noncrossing(gb, mb, seeds_b, y_seed_b, search_r)

    y_grid = np.arange(ov0, ov1, dtype=np.float64)
    y_src = np.arange(rb.shape[0], dtype=np.float64)
    k = len(seeds_b)
    n_chunks = 6
    c_edges = np.linspace(0, ov1 - ov0, n_chunks + 1, dtype=int)
    dx_grid = np.full((k, n_chunks), np.nan, dtype=np.float64)
    lag_top, lag_bot, xs_pos, snr_mid, snr_hi = [], [], [], [], []

    for i in range(k):
        a_s = la_ok[i, ov0:ov1]
        b_s = np.interp(y_grid - ty_rel, y_src, lb[i] + tx_rel, left=np.nan, right=np.nan)
        m = np.isfinite(a_s) & np.isfinite(b_s)
        if m.sum() < 400:
            continue
        xs_pos.append(float(np.nanmedian(a_s)))
        for ci in range(n_chunks):
            s0, s1 = int(c_edges[ci]), int(c_edges[ci + 1])
            mc = m[s0:s1]
            if mc.sum() >= 60:
                dx_grid[i, ci] = float(np.median(a_s[s0:s1][mc] - b_s[s0:s1][mc]))
        half = (ov1 - ov0) // 2
        lag_top.append(find_subpixel_lag(a_s[:half], b_s[:half], max_lag=16))
        lag_bot.append(find_subpixel_lag(a_s[half:], b_s[half:], max_lag=16))

        dx_i = float(np.median(a_s[m] - b_s[m]))
        lag_i, ncc_i = find_subpixel_lag_and_corr(a_s, b_s, max_lag=16)
        if ncc_i < 0.05 and abs(lag_i) >= 15.5:
            snr_mid.append(float("nan"))
            snr_hi.append(float("nan"))
            continue
        b_al = np.interp(y_grid - ty_rel - lag_i, y_src, lb[i] + tx_rel + dx_i, left=np.nan, right=np.nan)
        m2 = np.isfinite(a_s) & np.isfinite(b_al)
        edges = np.flatnonzero(np.diff(m2.astype(np.int8), prepend=0, append=0))
        as_list, bs_list = [], []
        for s_i, e_i in zip(edges[::2], edges[1::2]):
            if e_i - s_i >= 400:
                av = differentiate(a_s[s_i:e_i])[50:-50]
                bv = differentiate(b_al[s_i:e_i])[50:-50]
                as_list.append(av)
                bs_list.append(bv)
        if as_list:
            a_cat, b_cat = np.concatenate(as_list), np.concatenate(bs_list)
            snr_mid.append(band_snr_db_cross(a_cat, b_cat, fs_native, 1000, 3000))
            snr_hi.append(band_snr_db_cross(a_cat, b_cat, fs_native, 3000, 5500))
        else:
            snr_mid.append(float("nan"))
            snr_hi.append(float("nan"))

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0])
    fig.suptitle(f"{layer}: overlap inspection {fa['name']} vs {fb['name']} ({ov1 - ov0} rows, tx_rel={tx_rel:+.1f}, ty_rel={ty_rel:+.1f})")

    ax_dx = fig.add_subplot(gs[0, 0])
    d_med = float(np.nanmedian(dx_grid))
    im = ax_dx.imshow(dx_grid - d_med, aspect="auto", origin="lower", cmap="coolwarm", vmin=-3.0, vmax=3.0)
    ax_dx.set_title(f"Radial error dx - med({d_med:+.2f} px) across overlap")
    ax_dx.set_xlabel("Overlap row chunk (top -> bottom)")
    ax_dx.set_ylabel("Groove index k")
    fig.colorbar(im, ax=ax_dx, label="px")

    ax_lag = fig.add_subplot(gs[0, 1])
    if xs_pos:
        ax_lag.plot(xs_pos, lag_top, "-o", ms=3, lw=1.0, label="top half of overlap")
        ax_lag.plot(xs_pos, lag_bot, "-s", ms=3, lw=1.0, label="bottom half of overlap")
        ax_lag.axhline(0, color="gray", lw=0.7)
        ax_lag.legend(fontsize=8)
    ax_lag.set_title("Timing lag(x): tilt = angle error, curve = lens/cx")
    ax_lag.set_xlabel("Radius x (px)")
    ax_lag.set_ylabel("lag_y (px)")
    ax_lag.grid(alpha=0.25)

    ax_snr = fig.add_subplot(gs[0, 2])
    if xs_pos:
        ax_snr.plot(xs_pos, snr_mid, "-o", ms=3, lw=1.1, label="1-3 kHz SNR (dB)")
        ax_snr.plot(xs_pos, snr_hi, "-s", ms=3, lw=1.1, label="3-5.5 kHz SNR (dB)")
        ax_snr.axhline(0, color="red", ls="--", lw=0.8)
        ax_snr.legend(fontsize=8)
    ax_snr.set_title("Single-view repeatability SNR vs radius x")
    ax_snr.set_xlabel("Radius x (px)")
    ax_snr.set_ylabel("SNR (dB)")
    ax_snr.grid(alpha=0.25)

    # Bottom row: 3 zoomed green/magenta check crops (inner/chorus, mid, outer)
    w_music = int(seeds[-1]) if len(seeds) else ra.shape[1]
    crop_xs = [
        ("inner/chorus", max(0, 60)),
        ("mid music", max(0, w_music // 2 - 125)),
        ("outer music", max(0, w_music - 220)),
    ]
    cw, ch = 250, 250
    cy0 = max(ov0, ym_a - ch // 2)
    M = np.array([[1.0, 0.0, tx_rel], [0.0, 1.0, ty_rel]], dtype=np.float32)
    b_warp = cv2.warpAffine(rb, M, (ra.shape[1], ra.shape[0]), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    for col, (lbl, x0) in enumerate(crop_xs):
        ax = fig.add_subplot(gs[1, col])
        x1 = min(ra.shape[1], x0 + cw)
        va = np.clip((ra[cy0 : cy0 + ch, x0:x1] - 0.1) / 0.85, 0, 1)
        vb = np.clip((b_warp[cy0 : cy0 + ch, x0:x1] - 0.1) / 0.85, 0, 1)
        rgb = np.stack([vb, va, vb], axis=-1)  # green=frame A, magenta=frame B
        ax.imshow(rgb, origin="upper")
        ax.set_title(f"{lbl} x=[{x0}:{x1}] (green=A, magenta=B)")
        ax.set_xlabel("px")
        ax.set_ylabel("px")

    fig.tight_layout()
    p_out = out_dir / f"{layer}_overlap_f{pair_idx:02d}.png"
    fig.savefig(p_out, dpi=140)
    plt.close(fig)
    log.info(f"Saved {p_out}")
    return [p_out]


# --- 4. Audio-Linked Timestamp & Image Strip Inspector ------------------------

def cmd_at_time(
    layer: str,
    times_sec: list[float],
    win_ms: float = 12.0,
    find_worst: bool = False,
) -> list[Path]:
    out_dir = _ensure_viz_dir()
    reg, tr, _, d = _load_layer_state(layer)
    mat_rise = d["mat_rise"].astype(np.float64)
    mat_fall = d["mat_fall"].astype(np.float64)
    rev_len = int(d["rev_len"][0])
    dk = int(d["dk_f"][0])
    a_lag, b_lag, ov_mid = float(d["a_f"][0]), float(d["b_f"][0]), int(d["ov_mid_f"][0])
    rise_ok = bool(d["rise_ok"][0]) if "rise_ok" in d else True
    fs_native = rev_len / (60.0 / config.RPM)

    if rise_ok:
        both = np.isfinite(mat_rise) & np.isfinite(mat_fall)
        mat_rise = np.where(both, mat_rise, np.nan)
        mat_fall = np.where(both, mat_fall, np.nan)

    raw_f_pre, segs_map = _splice_with_map(mat_fall, rev_len, dk, a_lag, b_lag, ov_mid, fs_native)
    raw_f = raw_f_pre[::-1]
    raw_r = splice_full_spiral(mat_rise, rev_len, dk, a_lag, b_lag, ov_mid, fs_native)[0][::-1] if rise_ok else None

    sos_hp = signal.butter(3, config.HIGHPASS_HZ, "highpass", fs=fs_native, output="sos")
    vf_raw = differentiate(signal.sosfiltfilt(sos_hp, raw_f))
    vf_dc, _ = declick(vf_raw, fs_native, config.DECLICK_K)
    decrackle_k = _PROJECT.audio.effective_decrackle_k if _PROJECT is not None else 0.7 * config.DECLICK_K
    if decrackle_k > 0:
        vf_dc, _ = decrackle(vf_dc, fs_native, decrackle_k)
    riaa = make_riaa_sos(fs_native)
    sos_lp = signal.butter(4, min(config.LOWPASS_HZ, fs_native * 0.42), "lowpass", fs=fs_native, output="sos")
    af_riaa = signal.sosfiltfilt(sos_lp, signal.sosfilt(riaa, vf_dc))
    ar_riaa = None
    if raw_r is not None:
        vr_dc, _ = declick(differentiate(signal.sosfiltfilt(sos_hp, raw_r)), fs_native, config.DECLICK_K)
        if decrackle_k > 0:
            vr_dc, _ = decrackle(vr_dc, fs_native, decrackle_k)
        ar_riaa = signal.sosfiltfilt(sos_lp, signal.sosfilt(riaa, vr_dc))

    dur_s = len(raw_f) / fs_native
    targets = list(times_sec)
    if find_worst or not targets:
        # Pick the largest high-passed spike in vf_raw (outside first/last 0.5 s)
        m0, m1 = int(0.5 * fs_native), len(vf_raw) - int(0.5 * fs_native)
        w_idx = m0 + int(np.argmax(np.abs(vf_raw[m0:m1])))
        targets.append(w_idx / fs_native)
        log.info(f"  [find-worst] largest velocity spike at t={w_idx / fs_native:.2f} s")

    shifts = _frame_effective_shifts(reg, tr)
    frames = reg["frames"]
    frame_cache: dict[int, tuple[np.ndarray, float, float]] = {}
    frame_half_h: dict[int, float] = {}

    def _half_h(idx: int) -> float:
        if idx not in frame_half_h:
            if idx in frame_cache:
                frame_half_h[idx] = 0.5 * float(frame_cache[idx][0].shape[0])
            else:
                fi = frames[idx]
                raw_shape = np.load(_resolve_npy(fi["npy"]), mmap_mode="r").shape
                if "r_ref" in fi:
                    r_ref = float(fi["r_ref"])
                    frame_half_h[idx] = float(np.arctan2(float(raw_shape[1]) * 0.52, r_ref) * r_ref)
                else:
                    frame_half_h[idx] = 0.5 * float(raw_shape[0])
        return frame_half_h[idx]

    def _get_best_frame(y_glob: int) -> tuple[int, np.ndarray, float, float]:
        best_i, best_dist = 0, 1e9
        for i, (_, ty_e) in enumerate(shifts):
            dist = abs((ty_e + _half_h(i)) - y_glob)
            if dist < best_dist:
                best_dist = dist
                best_i = i
        if best_i not in frame_cache:
            raw_img = np.load(_resolve_npy(frames[best_i]["npy"])).astype(np.float32)
            rot, _ = unwrap_frame(raw_img, frames[best_i])
            tx_e, ty_e = shifts[best_i]
            frame_cache[best_i] = (rot, tx_e, ty_e)
        rot, tx_e, ty_e = frame_cache[best_i]
        return best_i, rot, tx_e, ty_e

    half_n = max(64, int(round(0.5 * win_ms * 1e-3 * fs_native)))
    saved: list[Path] = []
    for t_sec in targets:
        s_center = int(np.clip(round(t_sec * fs_native), half_n, len(raw_f) - 1 - half_n))
        s0, s1 = s_center - half_n, s_center + half_n
        t_rel_ms = (np.arange(s0, s1) - s_center) / fs_native * 1000.0

        s_pre_mid = (len(raw_f) - 1) - s_center
        gi, y_glob_mid = _lookup_groove_y(segs_map, s_pre_mid)
        y_glob_lo = max(0, y_glob_mid - half_n)
        y_glob_hi = min(mat_fall.shape[1], y_glob_mid + half_n)

        f_idx, rot, tx_e, ty_e = _get_best_frame(y_glob_mid)
        fh, fw = rot.shape
        x_fall_seg = mat_fall[gi, y_glob_lo:y_glob_hi] - tx_e
        x_rise_seg = mat_rise[gi, y_glob_lo:y_glob_hi] - tx_e
        x_center = float(np.nanmedian(x_fall_seg)) - 0.5 * _C.WALL_WIDTH if np.any(np.isfinite(x_fall_seg)) else fw * 0.5
        x_lo = max(0, int(np.floor(x_center - 65)))
        x_hi = min(fw, int(np.ceil(x_center + 65)))

        # Build time-aligned image strip (playback time left -> right, radius bottom -> top)
        yl_loc = int(round(y_glob_lo - ty_e))
        yh_loc = int(round(y_glob_hi - ty_e))
        strip_len = max(1, yh_loc - yl_loc)
        canvas = np.full((strip_len, x_hi - x_lo), np.nan, dtype=np.float32)
        src_lo = max(0, yl_loc)
        src_hi = min(fh, yh_loc)
        if src_hi > src_lo:
            canvas[src_lo - yl_loc : src_hi - yl_loc, :] = rot[src_lo:src_hi, x_lo:x_hi]
        # Reversed playback: high y_glob is earlier in time -> flip rows before transposing
        img_t = canvas[::-1, :].T
        y_arr_glob = np.arange(y_glob_lo, y_glob_hi)
        t_track_ms = ((y_glob_mid - y_arr_glob) / fs_native) * 1000.0
        dt_ms = 1000.0 / fs_native
        ext_t0 = ((y_glob_mid - (y_glob_hi - 1)) / fs_native) * 1000.0 - 0.5 * dt_ms
        ext_t1 = ((y_glob_mid - y_glob_lo) / fs_native) * 1000.0 + 0.5 * dt_ms

        repaired = np.abs(vf_dc[s0:s1] - vf_raw[s0:s1]) > 1e-9
        fig, axes = plt.subplots(4, 1, figsize=(15, 10), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.0, 0.7, 1.8]})
        fig.suptitle(
            f"{layer} @ t={s_center/fs_native:.3f} s / {dur_s:.1f} s | groove k={gi}, y_glob={y_glob_mid}, "
            f"frame {f_idx:02d} ({frames[f_idx]['name']})"
        )

        axes[0].plot(t_rel_ms, vf_raw[s0:s1], color="gray", lw=0.8, alpha=0.85, label="raw velocity (pre-RIAA)")
        axes[0].plot(t_rel_ms, vf_dc[s0:s1], color="tab:orange", lw=1.0, label="declicked")
        if np.any(repaired):
            axes[0].scatter(t_rel_ms[repaired], vf_dc[s0:s1][repaired], color="red", s=10, zorder=5, label=f"declick ({int(repaired.sum())} samp)")
        axes[0].set_ylabel("px / row")
        axes[0].set_title("Falling wall velocity (pre-RIAA)")
        axes[0].legend(fontsize=8, loc="upper right")
        axes[0].grid(alpha=0.25)

        if ar_riaa is not None:
            axes[1].plot(t_rel_ms, ar_riaa[s0:s1], color="tab:cyan", lw=0.9, alpha=0.85, label="L (rising)")
        axes[1].plot(t_rel_ms, af_riaa[s0:s1], color="tab:orange", lw=0.9, alpha=0.85, label="R (falling)")
        axes[1].set_ylabel("RIAA vel")
        axes[1].set_title("Decoded RIAA audio (L vs R)")
        axes[1].legend(fontsize=8, loc="upper right")
        axes[1].grid(alpha=0.25)

        w_seg = x_fall_seg - x_rise_seg
        axes[2].plot(t_track_ms, w_seg, color="tab:blue", lw=1.0)
        axes[2].axhline(_C.WALL_WIDTH, color="green", ls="--", lw=0.8)
        axes[2].set_ylabel("width (px)")
        axes[2].set_title("Instantaneous groove width (fall - rise)")
        axes[2].grid(alpha=0.25)

        vis_t = np.clip((img_t - 0.1) / 0.85, 0, 1)
        axes[3].imshow(vis_t, cmap="gray", aspect="auto", origin="lower", extent=[ext_t0, ext_t1, x_lo - 0.5, x_hi - 0.5])
        axes[3].plot(t_track_ms, x_rise_seg, color="cyan", lw=1.1, label="rising (L)")
        axes[3].plot(t_track_ms, x_fall_seg, color="orange", lw=1.1, label="falling (R)")
        axes[3].set_ylabel("radius x (px)")
        axes[3].set_xlabel("Time relative to center (ms)  [playback left -> right]")
        axes[3].set_title("Aligned unwrapped groove image (frame coordinates)")
        axes[3].legend(fontsize=8, loc="upper right")

        # Mark any frame-join boundary (start or nominal blend midpoint) crossing this window
        for j, (_, ty_j) in enumerate(shifts):
            for tag, y_mark in (("start", ty_j), ("~mid", ty_j + 0.5 * fh)):
                if y_glob_lo <= y_mark < y_glob_hi:
                    tm = ((y_glob_mid - y_mark) / fs_native) * 1000.0
                    for ax in axes:
                        ax.axvline(tm, color="yellow", ls="--", lw=0.8, alpha=0.8)
                    axes[3].text(tm, x_hi - 8, f"f{j:02d} {tag}", color="yellow", fontsize=7, rotation=90, va="top")

        fig.tight_layout()
        p_out = out_dir / f"{layer}_time_{s_center/fs_native:.2f}s.png"
        fig.savefig(p_out, dpi=140)
        plt.close(fig)
        saved.append(p_out)
        log.info(f"Saved {p_out}")
    return saved


# --- 5. Audio Comparison & Frame-Rate Tone Comb -------------------------------

def cmd_compare_audio(wav_paths: list[Path], n_frames: int, rpm: float, label: str, align_level: bool = True) -> list[Path]:
    out_dir = _ensure_viz_dir()
    loaded = []
    sr_ref = None
    for wp in wav_paths:
        if not wp.exists():
            continue
        x, sr = sf.read(str(wp), dtype="float64")
        if sr_ref is None:
            sr_ref = sr
        elif sr != sr_ref:
            raise ValueError(f"Sample rate mismatch: {wp} has {sr} Hz, expected {sr_ref} Hz")
        name = wp.stem
        if x.ndim == 2:
            x = 0.5 * (x[:, 0] + x[:, 1])
            name += " (mid)"
        loaded.append((name, x[: min(len(x), sr * 60)]))
    if not loaded or sr_ref is None:
        raise RuntimeError("No readable WAV files supplied to compare-audio.")

    f_fund = n_frames / (60.0 / rpm)
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0])
    fig.suptitle(f"Audio spectrum comparison ({label}) | frame-rate fundamental = {f_fund:.2f} Hz")

    ax_full = fig.add_subplot(gs[0, 0])
    ax_low = fig.add_subplot(gs[0, 1])

    for name, x in loaded:
        f_w, p_w = signal.welch(x, fs=sr_ref, nperseg=min(8192, max(512, len(x) // 2)))
        f_lo, p_lo = signal.welch(x, fs=sr_ref, nperseg=min(len(x), sr_ref * 4))  # 0.25 Hz bins
        if align_level:
            bm = (f_w >= 300) & (f_w <= 2000)
            ref = float(np.median(p_w[bm])) + 1e-20
            p_w = p_w / ref
            p_lo = p_lo / ref
        ax_full.semilogx(f_w[1:], 10.0 * np.log10(np.maximum(p_w[1:], 1e-20)), lw=1.1, alpha=0.85, label=name)
        m_lo = (f_lo >= 15) & (f_lo <= 350)
        ax_low.plot(f_lo[m_lo], 10.0 * np.log10(np.maximum(p_lo[m_lo], 1e-20)), lw=0.9, alpha=0.85, label=name)

    for h in range(1, 11):
        fh = f_fund * h
        if fh <= 350:
            ax_low.axvline(fh, color="red", ls=":", lw=0.7, alpha=0.65)
            ax_full.axvline(fh, color="red", ls=":", lw=0.4, alpha=0.3)

    ax_full.set_xlim(20, min(14_000, sr_ref // 2))
    ax_full.set_title("PSD (20 Hz - 14 kHz, red = frame-rate harmonics)")
    ax_full.set_xlabel("Frequency (Hz)")
    ax_full.set_ylabel("dB (rel 300-2k)" if align_level else "dB")
    ax_full.legend(fontsize=8)
    ax_full.grid(which="both", alpha=0.2)

    ax_low.set_xlim(15, 350)
    ax_low.set_title(f"Low-freq zoom (0.25 Hz res, dotted = {f_fund:.2f} Hz comb)")
    ax_low.set_xlabel("Frequency (Hz)")
    ax_low.set_ylabel("dB")
    ax_low.legend(fontsize=8)
    ax_low.grid(alpha=0.2)

    # Bottom: matched-scale spectrograms for first 2 files (or single file)
    n_spec = min(2, len(loaded))
    vmax_all = -1e9
    specs = []
    for name, x in loaded[:n_spec]:
        fq, tm, sxx = signal.spectrogram(x, fs=sr_ref, nperseg=2048, noverlap=1024, scaling="spectrum", mode="psd")
        db = 10.0 * np.log10(np.maximum(sxx, 1e-20))
        vmax_all = max(vmax_all, float(np.percentile(db, 99.9)))
        specs.append((name, fq, tm, db))
    vmin_all = vmax_all - 80.0
    for idx, (name, fq, tm, db) in enumerate(specs):
        ax = fig.add_subplot(gs[1, idx] if n_spec == 2 else gs[1, :])
        mesh = ax.pcolormesh(tm, fq, db, shading="auto", cmap="magma", vmin=vmin_all, vmax=vmax_all)
        ax.set_ylim(0, min(12_000, sr_ref // 2))
        ax.set_title(f"{name} (shared 80 dB scale)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        fig.colorbar(mesh, ax=ax, label="dB")

    fig.tight_layout()
    p_out = out_dir / f"compare_{label}.png"
    fig.savefig(p_out, dpi=135)
    plt.close(fig)
    log.info(f"Saved {p_out}")
    return [p_out]


# --- 6. HTML Gallery ----------------------------------------------------------

def cmd_gallery(layer: str) -> Path:
    out_dir = _ensure_viz_dir()
    imgs = sorted(out_dir.glob("*.png"))
    extras = []
    for pat in (f"{layer}_full_frame*.png", f"{layer}_full_spectrogram.png"):
        extras.extend(sorted(config.DEBUG_DIR.glob(pat)))

    cards = []
    for p in imgs:
        rel = html.escape(p.name)
        cards.append(
            f'<div class="card"><h3>{rel}</h3>'
            f'<a href="{rel}" target="_blank"><img src="{rel}" loading="lazy"></a></div>'
        )
    for p in extras:
        rel = html.escape(f"../{p.name}")
        name = html.escape(p.name)
        cards.append(
            f'<div class="card"><h3>{name}</h3>'
            f'<a href="{rel}" target="_blank"><img src="{rel}" loading="lazy"></a></div>'
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Vinyl Visual Debug Gallery ({html.escape(layer)})</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #14161a; color: #e6e8ec; margin: 20px; }}
  h1 {{ font-size: 20px; margin-bottom: 16px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap: 18px; }}
  .card {{ background: #1e2128; border: 1px solid #30343f; border-radius: 8px; padding: 10px; }}
  .card h3 {{ font-size: 13px; margin: 0 0 8px 0; color: #9fc5f8; word-break: break-all; }}
  .card img {{ width: 100%; height: auto; border-radius: 4px; display: block; }}
</style>
</head>
<body>
  <h1>Optical Vinyl Visual Debug Gallery — {html.escape(layer)}</h1>
  <div class="grid">{''.join(cards)}</div>
</body>
</html>
"""
    idx_path = out_dir / "index.html"
    idx_path.write_text(page, encoding="utf-8")
    log.info(f"Saved gallery: {idx_path} ({len(cards)} images)")
    return idx_path


# --- CLI ----------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Visual debugging suite for the optical vinyl decoder.")
    p.add_argument("--project", type=Path, default=None, help="project.toml (default: ./project.toml if present)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_dash = sub.add_parser("dashboard", help="Seam/drift/width/loop dashboard + full-revolution groove heatmap")
    p_dash.add_argument("--layer", default=None)

    p_zoom = sub.add_parser("zoom", help="Zoomed groove overlay, clipping mask, RISE_CAP check, and Sobel cross-section")
    p_zoom.add_argument("--layer", default=None)
    p_zoom.add_argument("--frame", type=int, default=0)
    p_zoom.add_argument("--x", default=None, metavar="X0:X1")
    p_zoom.add_argument("--y", default=None, metavar="Y0:Y1")

    p_ov = sub.add_parser("overlap", help="Two-frame overlap repeatability, radial/lag maps, SNR vs radius, green/magenta crops")
    p_ov.add_argument("--layer", default=None)
    p_ov.add_argument("--pair", type=int, default=5)

    p_t = sub.add_parser("at-time", help="Link decoded audio timestamp directly to velocity, declick hits, width, and groove pixels")
    p_t.add_argument("--layer", default=None)
    p_t.add_argument("--time", type=float, nargs="*", default=[])
    p_t.add_argument("--win-ms", type=float, default=12.0)
    p_t.add_argument("--find-worst", action="store_true")

    p_cmp = sub.add_parser("compare-audio", help="Shared-scale PSD, frame-rate buzz comb, and spectrograms")
    p_cmp.add_argument("--layer", default=None)
    p_cmp.add_argument("--wavs", type=Path, nargs="+", default=None)
    p_cmp.add_argument("--label", default="auto")
    p_cmp.add_argument("--no-align-level", action="store_true")

    p_gal = sub.add_parser("gallery", help="Build debug/viz/index.html")
    p_gal.add_argument("--layer", default=None)

    p_all = sub.add_parser("all", help="Run every diagnostic and build index.html")
    p_all.add_argument("--layer", default=None)
    p_all.add_argument("--pair", type=int, default=5)

    args = p.parse_args()
    global _PROJECT
    proj_path = default_project_path(args.project)
    _PROJECT = load_project(proj_path) if proj_path else None
    if _PROJECT is not None:
        config.RAW_DIR, config.CACHE_DIR, config.DEBUG_DIR, config.OUT_DIR = (
            _PROJECT.raw_dir, _PROJECT.cache_dir, _PROJECT.debug_dir, _PROJECT.out_dir)
        config.RPM = _PROJECT.rpm
        config.HIGHPASS_HZ = _PROJECT.audio.highpass_hz
        config.LOWPASS_HZ = _PROJECT.audio.lowpass_hz
        config.DECLICK_K = _PROJECT.audio.declick_k
        config.SEARCH_RADIUS_FRAC = _PROJECT.tracking.search_radius_frac
    if args.layer is None:
        args.layer = _PROJECT.layer_names[0] if _PROJECT is not None else "outer"
    elif _PROJECT is not None and args.layer not in _PROJECT.layer_names:
        p.error(f"--layer must be one of {list(_PROJECT.layer_names)}, got {args.layer!r}")

    if args.cmd == "dashboard":
        cmd_dashboard(args.layer)
    elif args.cmd == "zoom":
        cmd_zoom(args.layer, args.frame, args.x, args.y)
    elif args.cmd == "overlap":
        cmd_overlap(args.layer, args.pair)
    elif args.cmd == "at-time":
        cmd_at_time(args.layer, args.time, win_ms=args.win_ms, find_worst=args.find_worst)
    elif args.cmd == "compare-audio":
        _, reg = load_registration_global(config.CACHE_DIR / args.layer)
        wavs = args.wavs or [
            config.OUT_DIR / f"{args.layer}_full_mono_best.wav",
            config.OUT_DIR / f"{args.layer}_full_falling.wav",
            config.OUT_DIR / f"{args.layer}_full_rising.wav",
            config.OUT_DIR / f"{args.layer}_full_mono_avg.wav",
        ]
        lbl = args.label if args.label != "auto" else args.layer
        cmd_compare_audio(wavs, len(reg["frames"]), config.RPM, lbl, align_level=not args.no_align_level)
    elif args.cmd == "gallery":
        cmd_gallery(args.layer)
    elif args.cmd == "all":
        _, reg = load_registration_global(config.CACHE_DIR / args.layer)
        n_f = len(reg["frames"])
        cmd_dashboard(args.layer)
        cmd_zoom(args.layer, 0, None, None)
        cmd_zoom(args.layer, n_f - 1, None, None)
        cmd_overlap(args.layer, min(args.pair, n_f - 2))
        d_mat = np.load(config.CACHE_DIR / args.layer / "full_matrix.npz")
        est_dur = (d_mat["mat_fall"].shape[0] * int(d_mat["rev_len"][0])) / (int(d_mat["rev_len"][0]) / (60.0 / config.RPM))
        sample_ts = [round(est_dur * frac, 1) for frac in (0.05, 0.45, 0.85)]
        cmd_at_time(args.layer, sample_ts, win_ms=12.0, find_worst=True)
        wavs = [
            config.OUT_DIR / f"{args.layer}_full_mono_best.wav",
            config.OUT_DIR / f"{args.layer}_full_falling.wav",
            config.OUT_DIR / f"{args.layer}_full_rising.wav",
            config.OUT_DIR / f"{args.layer}_full_mono_avg.wav",
        ]
        if any(w.exists() for w in wavs):
            cmd_compare_audio(wavs, n_f, config.RPM, args.layer)
        cmd_gallery(args.layer)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
