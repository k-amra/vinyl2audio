from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt

from vinyl2audio import legacy_config as config
from vinyl2audio.imaging.unwrap import polar_unwrap_raw90
from vinyl2audio.io import PipelineError, load_json, save_json
from vinyl2audio.registration.features import make_polar_y_feature
from vinyl2audio.settings import Project, default_project_path, load_project, resolve_npy_path

import logging

log = logging.getLogger(__name__)


def _resolve_npy(raw: str, project: Project | None) -> Path:
    return resolve_npy_path(raw, project) if project is not None else Path(raw)


def _to_uint8_vis(img: np.ndarray) -> np.ndarray:
    return np.clip((img - 0.1) / 0.85 * 255.0, 0, 255).astype(np.uint8)


def _sift_pair_center(
    img_a_raw: np.ndarray,
    img_b_raw: np.ndarray,
    scale: float = 0.35,
) -> tuple[float, float, float, int] | None:
    """
    Estimate rigid rotation center (cx, cy) and angle dtheta (deg) mapping B -> A
    in rot90(k=1) sensor coordinates via SIFT + RANSAC partial affine.
    """
    ra = np.rot90(img_a_raw, k=1)
    rb = np.rot90(img_b_raw, k=1)
    ga = _to_uint8_vis(cv2.resize(ra, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    gb = _to_uint8_vis(cv2.resize(rb, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA))

    sift = cv2.SIFT_create(nfeatures=4000)
    ka, da = sift.detectAndCompute(ga, None)
    kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return None

    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.72 * n.distance]
    if len(good) < 8:
        return None

    pa = np.float32([ka[m.queryIdx].pt for m in good]) / scale
    pb = np.float32([kb[m.trainIdx].pt for m in good]) / scale
    cv2.setRNGSeed(0)
    M, inl = cv2.estimateAffinePartial2D(pb, pa, method=cv2.RANSAC, ransacReprojThreshold=15.0)
    n_inl = int(inl.sum()) if inl is not None else 0
    if M is None or n_inl < 5:
        return None

    sc = float(np.hypot(M[0, 0], M[1, 0]))
    ang_deg = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    if not (0.985 <= sc <= 1.015) or not (3.0 <= abs(ang_deg) <= 20.0):
        return None

    th = np.radians(ang_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=np.float64)
    try:
        c = np.linalg.solve(np.eye(2) - R, M[:, 2].astype(np.float64))
    except np.linalg.LinAlgError:
        return None
    if not (5000.0 <= abs(c[0]) <= 60000.0):
        return None
    return float(c[0]), float(c[1]), ang_deg, n_inl


def _detect_camera_segments(frames: list[dict], angle_jump_deg: float = 0.75) -> list[tuple[int, int]]:
    """
    Split frame list into contiguous segments sharing the same camera pose,
    detecting jumps in unwrapped canonical angle (mod 180 deg).
    """
    angs = []
    for f in frames:
        a = float(f["canon_angle_deg"])
        if a < 0:
            a += 180.0
        angs.append(a)

    segs: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(angs)):
        if abs(angs[i] - angs[i - 1]) > angle_jump_deg:
            segs.append((start, i))
            start = i
    segs.append((start, len(angs)))
    return segs


def calibrate_layer_centers(
    frames: list[dict],
    per_segment_cx: bool = False,
    centers_json: Path | None = None,
    project: Project | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[int, int]], float, float, float, float, float]:
    """
    Auto-calibrate polar center (cx, cy) per camera-pose segment using SIFT
    on sampled pairs inside each segment, sharing the layer's median cx.
    Returns (per_frame_centers, segments, r_min, r_max, r_ref).
    """
    segs = _detect_camera_segments(frames)
    if centers_json is not None:
        cal = load_json(centers_json)
        cxs_in = cal["cxs"]
        cys_in = cal["cys"]
        g1 = float(cal.get("g1", 0.0))
        g2 = float(cal.get("g2", 0.0))
        if len(cxs_in) != len(segs) or len(cys_in) != len(segs):
            raise RuntimeError(
                f"{centers_json} has {len(cxs_in)} segment(s), but {len(segs)} detected: {segs}"
            )
        per_frame: list[tuple[float, float]] = [(0.0, 0.0)] * len(frames)
        log.info(f"  Using fitted geometry from {centers_json} (g1={g1:+.6f}, g2={g2:+.6f}) for {len(segs)} segment(s):")
        for (s0, s1), cx_seg, cy_seg in zip(segs, cxs_in, cys_in):
            cx_f, cy_f = float(cx_seg), float(cy_seg)
            if cx_f >= 0:
                raise RuntimeError(f"Expected cx < 0 for rot90(k=1), got {cx_f:+.1f}")
            log.info(f"    Segment [{s0}..{s1-1}]: center=({cx_f:+.1f}, {cy_f:+.1f})")
            for i in range(s0, s1):
                per_frame[i] = (cx_f, cy_f)
        w_rot = float(frames[0]["shape"][0])
        cxs_used = [c[0] for c in per_frame]
        r_min = -float(np.min(cxs_used)) + 50.0
        r_max = -float(np.max(cxs_used)) + w_rot - 44.0
        r_ref = 0.5 * (r_min + r_max)
        return per_frame, segs, r_min, r_max, r_ref, g1, g2
    all_cxs: list[float] = []
    seg_centers: list[tuple[float, float] | None] = []

    log.info(f"  Detected {len(segs)} camera-pose segment(s): {segs}")
    for s0, s1 in segs:
        seg_len = s1 - s0
        if seg_len < 2:
            seg_centers.append(None)
            continue
        # Sample up to 9 evenly spaced adjacent pairs in this segment
        n_try = min(9, seg_len - 1)
        pair_starts = sorted(set(np.linspace(s0, s1 - 2, n_try).astype(int).tolist()))
        hits: list[tuple[float, float, int]] = []
        for idx in pair_starts:
            ia = np.load(_resolve_npy(frames[idx]["npy"], project)).astype(np.float32)
            ib = np.load(_resolve_npy(frames[idx + 1]["npy"], project)).astype(np.float32)
            res = _sift_pair_center(ia, ib)
            if res is not None:
                cx, cy, ang, n_inl = res
                hits.append((cx, cy, n_inl))
                all_cxs.append(cx)
                log.info(
                    f"    [calib] {frames[idx]['name']}->{frames[idx+1]['name']}: "
                    f"inl={n_inl:2d} ang={ang:+6.2f}° center=({cx:+9.1f}, {cy:+7.1f})"
                )
        if hits:
            cx_m = float(np.median([h[0] for h in hits]))
            cy_m = float(np.median([h[1] for h in hits]))
            seg_centers.append((cx_m, cy_m, len(hits)))
        else:
            seg_centers.append(None)

    if not all_cxs:
        raise RuntimeError("Failed to calibrate turntable center (cx, cy) via SIFT for any pair!")

    cx_layer = float(np.median(all_cxs))

    if cx_layer >= 0:
        raise RuntimeError(f"Record center is on the right (cx={cx_layer:+.1f}); flip to np.rot90(..., k=3).")
    # Fill any missing segment using nearest calibrated segment's cy (by frame distance, then segment index)
    calibrated = [(idx, segs[idx], sc[1]) for idx, sc in enumerate(seg_centers) if sc is not None]
    per_frame: list[tuple[float, float]] = [(cx_layer, calibrated[0][2])] * len(frames)
    for seg_i, ((s0, s1), sc) in enumerate(zip(segs, seg_centers)):
        if sc is not None:
            cy_seg = sc[1]
        else:
            mid = 0.5 * (s0 + s1)
            nearest = min(
                calibrated,
                key=lambda item: (abs(0.5 * (item[1][0] + item[1][1]) - mid), abs(item[0] - seg_i)),
            )
            cy_seg = nearest[2]
            log.warning(
                f"    [WARN] Segment [{s0}..{s1-1}] has no SIFT calibration; using nearest calibrated segment cy={cy_seg:+.1f}"
            )
        cx_seg = cx_layer
        if sc is not None:
            delta_cx = sc[0] - cx_layer
            if abs(delta_cx) > 50.0:
                log.warning(f"    [WARN] Segment [{s0}..{s1-1}] median cx={sc[0]:+.1f} differs from layer median by {delta_cx:+.1f} px ({sc[2]} hits)")
            if per_segment_cx and sc[2] >= 2:
                cx_seg = sc[0]
        log.info(f"  Segment [{s0}..{s1-1}]: center=({cx_seg:+.1f}, {cy_seg:+.1f})")
        for i in range(s0, s1):
            per_frame[i] = (cx_seg, cy_seg)

    # rot90(k=1) width from raw frame shape (H_raw, W_raw) -> (W_raw, H_raw)
    w_rot = float(frames[0]["shape"][0])
    cxs_used = [c[0] for c in per_frame]
    r_min = -float(np.min(cxs_used)) + 50.0
    r_max = -float(np.max(cxs_used)) + w_rot - 44.0
    r_ref = 0.5 * (r_min + r_max)
    return per_frame, segs, r_min, r_max, r_ref, 0.0, 0.0


def subpixel_2d(res: np.ndarray, x: int, y: int) -> tuple[float, float]:
    h, w = res.shape
    dx = 0.0
    dy = 0.0
    if 0 < x < w - 1:
        l, c, r = float(res[y, x - 1]), float(res[y, x]), float(res[y, x + 1])
        d = l - 2.0 * c + r
        if abs(d) > 1e-12:
            dx = float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
    if 0 < y < h - 1:
        t, c, b = float(res[y - 1, x]), float(res[y, x]), float(res[y + 1, x])
        d = t - 2.0 * c + b
        if abs(d) > 1e-12:
            dy = float(np.clip(0.5 * (t - b) / d, -0.5, 0.5))
    return dx, dy


def match_polar_pair(
    feat_a: np.ndarray,
    mask_a: np.ndarray,
    feat_b: np.ndarray,
    mask_b: np.ndarray,
    scale: float,
) -> tuple[float, float, float, int]:
    """
    Bidirectional multi-patch NCC matching on polar Y-modulation features.
    Returns (score, dx_B2A_full, dy_B2A_full, n_inliers).
    """
    ha, wa = feat_a.shape
    hb, wb = feat_b.shape
    ph = max(90, min(int(0.14 * min(ha, hb)), 220))
    pw = max(120, min(int(0.58 * min(wa, wb)), 650))

    cands: list[tuple[float, float, float]] = []
    pyfs = [0.08, 0.18, 0.28, 0.40, 0.52, 0.64, 0.76]

    # B -> A
    px_b = (wb - pw) // 2
    for pyf in pyfs:
        py_b = int(hb * pyf)
        if py_b + ph >= hb:
            continue
        if np.mean(mask_b[py_b : py_b + ph, px_b : px_b + pw] > 127) < 0.90:
            continue
        patch = feat_b[py_b : py_b + ph, px_b : px_b + pw]
        if float(np.std(patch)) < 1e-4:
            continue
        res = cv2.matchTemplate(feat_a, patch, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        mx, my = max_loc
        if np.mean(mask_a[my : my + ph, mx : mx + pw] > 127) >= 0.85:
            sx, sy = subpixel_2d(res, mx, my)
            cands.append((float(max_val), (mx + sx - px_b) / scale, (my + sy - py_b) / scale))

    # A -> B
    px_a = (wa - pw) // 2
    for pyf in pyfs:
        py_a = int(ha * pyf)
        if py_a + ph >= ha:
            continue
        if np.mean(mask_a[py_a : py_a + ph, px_a : px_a + pw] > 127) < 0.90:
            continue
        patch = feat_a[py_a : py_a + ph, px_a : px_a + pw]
        if float(np.std(patch)) < 1e-4:
            continue
        res = cv2.matchTemplate(feat_b, patch, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        mx, my = max_loc
        if np.mean(mask_b[my : my + ph, mx : mx + pw] > 127) >= 0.85:
            sx, sy = subpixel_2d(res, mx, my)
            cands.append((float(max_val), (px_a - (mx + sx)) / scale, (py_a - (my + sy)) / scale))

    if not cands:
        return -1.0, 0.0, 0.0, 0

    best_sum = -1e9
    best_inl: list[tuple[float, float, float]] = []
    for _, dx0, dy0 in cands:
        inl = [c for c in cands if abs(c[1] - dx0) <= 22.0 and abs(c[2] - dy0) <= 22.0]
        score_sum = sum(max(0.0, c[0]) for c in inl)
        if score_sum > best_sum:
            best_sum = score_sum
            best_inl = inl

    dx = float(np.median([c[1] for c in best_inl]))
    dy = float(np.median([c[2] for c in best_inl]))
    top = sorted([c[0] for c in best_inl], reverse=True)
    score = float(np.mean(top[: min(3, len(top))]))
    return score, dx, dy, len(best_inl)


def refine_polar_shift(
    img_a_raw: np.ndarray,
    center_a: tuple[float, float],
    img_b_raw: np.ndarray,
    center_b: tuple[float, float],
    r_min: float,
    r_max: float,
    r_ref: float,
    dx_init: float,
    dy_init: float,
    scale: float = 0.50,
    g1: float = 0.0,
    g2: float = 0.0,
) -> tuple[float, float, float]:
    """
    Fine sub-pixel translation refinement inside the overlap region at higher scale.
    """
    ua, ma = polar_unwrap_raw90(img_a_raw, center_a[0], center_a[1], r_min, r_max, r_ref, scale=scale, interpolation=cv2.INTER_LINEAR, g1=g1, g2=g2)
    ub, mb = polar_unwrap_raw90(img_b_raw, center_b[0], center_b[1], r_min, r_max, r_ref, scale=scale, interpolation=cv2.INTER_LINEAR, g1=g1, g2=g2)
    fa = make_polar_y_feature(ua, ma, blur_y=29)
    fb = make_polar_y_feature(ub, mb, blur_y=29)

    ha, wa = fa.shape
    hb, wb = fb.shape
    dx = dx_init * scale
    dy = dy_init * scale

    ox0 = max(0, int(np.floor(dx)))
    oy0 = max(0, int(np.floor(dy)))
    ox1 = min(wa, int(np.ceil(wb + dx)))
    oy1 = min(ha, int(np.ceil(hb + dy)))
    if ox1 - ox0 < 150 or oy1 - oy0 < 150:
        return dx_init, dy_init, -1.0

    # Local template search with ±24 px margin around coarse shift
    margin = int(round(30 * scale))
    bx0 = max(margin, int(round(ox0 - dx)) + margin)
    by0 = max(margin, int(round(oy0 - dy)) + margin)
    bx1 = min(wb - margin, int(round(ox1 - dx)) - margin)
    by1 = min(hb - margin, int(round(oy1 - dy)) - margin)
    if bx1 - bx0 < 100 or by1 - by0 < 100:
        return dx_init, dy_init, -1.0

    tpl = fb[by0:by1, bx0:bx1]
    ax0 = max(0, int(round(bx0 + dx)) - margin)
    ay0 = max(0, int(round(by0 + dy)) - margin)
    ax1 = min(wa, int(round(bx1 + dx)) + margin)
    ay1 = min(ha, int(round(by1 + dy)) + margin)
    if ax1 - ax0 <= tpl.shape[1] or ay1 - ay0 <= tpl.shape[0]:
        return dx_init, dy_init, -1.0

    res = cv2.matchTemplate(fa[ay0:ay1, ax0:ax1], tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    sx, sy = subpixel_2d(res, max_loc[0], max_loc[1])
    dx_new = (ax0 + max_loc[0] + sx - bx0) / scale
    dy_new = (ay0 + max_loc[1] + sy - by0) / scale
    if abs(dx_new - dx_init) <= 40.0 and abs(dy_new - dy_init) <= 40.0:
        return float(dx_new), float(dy_new), float(max_val)
    return dx_init, dy_init, float(max_val)


def save_seam_debug(
    out_path: Path,
    img_a_raw: np.ndarray,
    center_a: tuple[float, float],
    img_b_raw: np.ndarray,
    center_b: tuple[float, float],
    r_min: float,
    r_max: float,
    r_ref: float,
    dx_b2a: float,
    dy_b2a: float,
    title: str,
    g1: float = 0.0,
    g2: float = 0.0,
) -> None:
    s = 0.25
    ua, _ = polar_unwrap_raw90(img_a_raw, center_a[0], center_a[1], r_min, r_max, r_ref, scale=s, interpolation=cv2.INTER_LINEAR, g1=g1, g2=g2)
    ub, _ = polar_unwrap_raw90(img_b_raw, center_b[0], center_b[1], r_min, r_max, r_ref, scale=s, interpolation=cv2.INTER_LINEAR, g1=g1, g2=g2)
    dx, dy = dx_b2a * s, dy_b2a * s

    x0 = int(np.floor(min(0, dx)))
    y0 = int(np.floor(min(0, dy)))
    x1 = int(np.ceil(max(ua.shape[1], ub.shape[1] + dx)))
    y1 = int(np.ceil(max(ua.shape[0], ub.shape[0] + dy)))
    cw, ch = x1 - x0, y1 - y0
    canvas = np.zeros((ch, cw, 3), dtype=np.float32)

    ay, ax = -y0, -x0
    a_clip = np.clip((ua - 0.1) / 0.85, 0, 1)
    canvas[ay : ay + ua.shape[0], ax : ax + ua.shape[1], 0] = a_clip

    M = np.array([[1.0, 0.0, dx - x0], [0.0, 1.0, dy - y0]], dtype=np.float32)
    b_warp = cv2.warpAffine(np.clip((ub - 0.1) / 0.85, 0, 1), M, (cw, ch), flags=cv2.INTER_LINEAR)
    canvas[:, :, 1] = b_warp
    canvas[:, :, 2] = 0.5 * (canvas[:, :, 0] + canvas[:, :, 1])

    fig, ax_plt = plt.subplots(figsize=(7, 10))
    ax_plt.imshow(np.clip(canvas, 0, 1))
    ax_plt.set_title(title, fontsize=9)
    ax_plt.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def register_layer(
    layer_name: str,
    per_segment_cx: bool = False,
    centers_json: Path | None = None,
    project: Project | None = None,
) -> None:
    layer_cache = config.CACHE_DIR / layer_name
    meta_path = layer_cache / "meta.json"
    if not meta_path.is_file():
        hint = str(project.root / "project.toml") if project is not None else "<project.toml>"
        raise PipelineError(f"Missing {meta_path}; run `vinyl2audio preprocess {hint} --layer {layer_name}` first.")
    meta = load_json(meta_path)
    frames = meta["frames"]
    n = len(frames)
    if n < 2:
        log.info(f"[{layer_name}] Need at least 2 frames.")
        return

    seam_dir = config.DEBUG_DIR / f"{layer_name}_seams"
    seam_dir.mkdir(parents=True, exist_ok=True)
    for old_png in seam_dir.glob("*.png"):
        old_png.unlink()

    log.info(f"\n=== Polar-registering layer '{layer_name}' ({n} frames) ===")
    centers, segs, r_min, r_max, r_ref, g1, g2 = calibrate_layer_centers(
        frames, per_segment_cx=per_segment_cx, centers_json=centers_json, project=project
    )
    expected_rev_px = 2.0 * np.pi * r_ref
    log.info(f"  r_min={r_min:.1f} r_max={r_max:.1f} r_ref={r_ref:.1f} -> expected circumference={expected_rev_px:.1f} px")

    reg_scale = config.REG_SCALE
    def load_feat(i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raw = np.load(_resolve_npy(frames[i]["npy"], project)).astype(np.float32)
        u, m = polar_unwrap_raw90(raw, centers[i][0], centers[i][1], r_min, r_max, r_ref, scale=reg_scale, interpolation=cv2.INTER_LINEAR, g1=g1, g2=g2)
        feat = make_polar_y_feature(u, m, blur_y=25)
        return raw, feat, m

    placed = [
        {
            "order_idx": 0,
            "orig_idx": frames[0]["idx"],
            "name": frames[0]["name"],
            "npy": frames[0]["npy"],
            "cx": float(centers[0][0]),
            "cy": float(centers[0][1]),
            "g1": float(g1),
            "g2": float(g2),
            "r_min": float(r_min),
            "r_max": float(r_max),
            "r_ref": float(r_ref),
            "tx": 0.0,
            "ty": 0.0,
            "est_pitch_px": float(frames[0]["est_pitch_px"]),
            "seam_score": 1.0,
            "fine_cc": 1.0,
            "dx_from_prev": 0.0,
            "dy_from_prev": 0.0,
        }
    ]

    raw_prev, feat_prev, mask_prev = load_feat(0)
    center_prev = centers[0]
    tx_prev, ty_prev = 0.0, 0.0

    for i in range(1, n):
        raw_cur, feat_cur, mask_cur = load_feat(i)
        center_cur = centers[i]
        score, dx, dy, n_inl = match_polar_pair(feat_prev, mask_prev, feat_cur, mask_cur, reg_scale)
        dx_f, dy_f, fine_cc = refine_polar_shift(
            raw_prev, center_prev, raw_cur, center_cur, r_min, r_max, r_ref, dx, dy, scale=0.50, g1=g1, g2=g2
        )
        tx_cur = tx_prev + dx_f
        ty_cur = ty_prev + dy_f
        flag = " LOW!" if max(score, fine_cc) < 0.20 or n_inl < 2 else ""
        log.info(
            f"  [{i:02d}/{n-1}] {frames[i-1]['name']} -> {frames[i]['name']} | "
            f"dx={dx_f:+6.1f} dy={dy_f:+7.1f} inl={n_inl} ncc={score:.3f} fine={fine_cc:.3f}{flag}"
        )

        # Save seam images for first, segment boundaries, middle, last, and any weak seam
        seg_starts = {s0 for s0, _ in segs if s0 > 0}
        if i in (1, n // 2, n - 1) or i in seg_starts or flag:
            save_seam_debug(
                seam_dir / f"seam_{i:02d}_{frames[i-1]['name']}_{frames[i]['name']}.png",
                raw_prev,
                center_prev,
                raw_cur,
                center_cur,
                r_min,
                r_max,
                r_ref,
                dx_f,
                dy_f,
                f"{frames[i-1]['name']} -> {frames[i]['name']} | dx={dx_f:+.1f} dy={dy_f:+.1f} ncc={score:.3f} fine={fine_cc:.3f}",
                g1=g1, g2=g2,
            )

        placed.append(
            {
                "order_idx": i,
                "orig_idx": frames[i]["idx"],
                "name": frames[i]["name"],
                "npy": frames[i]["npy"],
                "cx": float(center_cur[0]),
                "cy": float(center_cur[1]),
                "g1": float(g1),
                "g2": float(g2),
                "r_min": float(r_min),
                "r_max": float(r_max),
                "r_ref": float(r_ref),
                "tx": float(tx_cur),
                "ty": float(ty_cur),
                "est_pitch_px": float(frames[i]["est_pitch_px"]),
                "seam_score": float(score),
                "fine_cc": float(fine_cc),
                "dx_from_prev": float(dx_f),
                "dy_from_prev": float(dy_f),
            }
        )

        raw_prev, feat_prev, mask_prev = raw_cur, feat_cur, mask_cur
        center_prev = center_cur
        tx_prev, ty_prev = tx_cur, ty_cur

    median_dy = float(np.median([f["dy_from_prev"] for f in placed[1:]]))

    # Loop closure: last frame -> first frame
    raw_first, feat_first, mask_first = load_feat(0)
    l_score, l_dx, l_dy, l_inl = match_polar_pair(feat_prev, mask_prev, feat_first, mask_first, reg_scale)
    l_dx_f, l_dy_f, l_fine = refine_polar_shift(
        raw_prev, center_prev, raw_first, centers[0], r_min, r_max, r_ref, l_dx, l_dy, scale=0.50, g1=g1, g2=g2
    )
    loop_tx = placed[-1]["tx"] + l_dx_f
    loop_ty = placed[-1]["ty"] + l_dy_f
    # If the frame sequence walked toward -Y, reverse frame order & shift origin
    # so +Y always moves forward (required by compute_loop_links).
    loop_img_a, loop_ctr_a = raw_prev, center_prev
    loop_img_b, loop_ctr_b = raw_first, centers[0]
    if median_dy < 0:
        log.info("  Sequence walked toward -Y; reversing placed order so +Y moves forward.")
        last_tx, last_ty = placed[-1]["tx"], placed[-1]["ty"]
        old_dxs = [float(f["dx_from_prev"]) for f in placed]
        old_dys = [float(f["dy_from_prev"]) for f in placed]
        placed = list(reversed(placed))
        for new_i, f in enumerate(placed):
            f["order_idx"] = new_i
            f["tx"] = float(f["tx"] - last_tx)
            f["ty"] = float(f["ty"] - last_ty)
            if new_i == 0:
                f["dx_from_prev"] = 0.0
                f["dy_from_prev"] = 0.0
            else:
                orig_idx = len(placed) - new_i
                f["dx_from_prev"] = float(-old_dxs[orig_idx])
                f["dy_from_prev"] = float(-old_dys[orig_idx])
        loop_tx, loop_ty = -loop_tx, -loop_ty
        l_dx_f, l_dy_f = -l_dx_f, -l_dy_f
        median_dy = -median_dy
        loop_img_a, loop_ctr_a = raw_first, centers[0]
        loop_img_b, loop_ctr_b = raw_prev, center_prev
    rev_err_pct = 100.0 * abs(loop_ty - expected_rev_px) / expected_rev_px
    loop_closed = bool(max(l_score, l_fine) >= 0.20 and l_inl >= 2 and rev_err_pct < 5.0)
    if rev_err_pct > 1.5:
        log.warning(f"    [WARN] loop circumference error is {rev_err_pct:.2f}% ({loop_ty - expected_rev_px:+.0f} px)")
    log.info(
        f"  [LOOP] {placed[-1]['name']} -> {placed[0]['name']} | "
        f"dx={l_dx_f:+.1f} dy={l_dy_f:+.1f} inl={l_inl} ncc={l_score:.3f} fine={l_fine:.3f} | "
        f"rev_len_px={loop_ty:.1f} (2pi*r_ref={expected_rev_px:.1f}, err={rev_err_pct:.3f}%) | closed={loop_closed}"
    )
    save_seam_debug(
        seam_dir / f"seam_LOOP_{placed[-1]['name']}_{placed[0]['name']}.png",
        loop_img_a,
        loop_ctr_a,
        loop_img_b,
        loop_ctr_b,
        r_min,
        r_max,
        r_ref,
        l_dx_f,
        l_dy_f,
        f"LOOP: {placed[-1]['name']} -> {placed[0]['name']} | rev_len={loop_ty:.0f}px ncc={l_score:.3f} fine={l_fine:.3f}",
        g1=g1, g2=g2,
    )

    out = {
        "layer": layer_name,
        "mode": "polar_raw90",
        "r_min": float(r_min),
        "r_max": float(r_max),
        "r_ref": float(r_ref),
        "g1": float(g1),
        "g2": float(g2),
        "expected_rev_px": float(expected_rev_px),
        "frames": placed,
        "median_dy": float(abs(median_dy)),
        "median_pitch_px": float(np.median([f["est_pitch_px"] for f in placed])),
        "loop_closure": {
            "closed": loop_closed,
            "score": float(l_score),
            "fine_cc": float(l_fine),
            "dx_last_to_first": float(l_dx_f),
            "dy_last_to_first": float(l_dy_f),
            "virtual_first_tx": float(loop_tx),
            "virtual_first_ty": float(loop_ty),
            "rev_length_px": float(loop_ty) if loop_closed else None,
        },
    }
    save_json(layer_cache / "registration.json", out)
    log.info(f"Saved {layer_cache / 'registration.json'} and seams in {seam_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=None, help="project.toml (default: ./project.toml if present)")
    parser.add_argument("--layer", default="all")
    parser.add_argument("--per-segment-cx", action="store_true", help="Allow separate cx per pose segment (>=2 SIFT hits)")
    parser.add_argument("--centers-json", type=Path, default=None, help="JSON with per-segment cxs/cys from tilt fitting")
    args = parser.parse_args()

    proj_path = default_project_path(args.project)
    project = load_project(proj_path) if proj_path else None
    if project is not None:
        config.RAW_DIR, config.CACHE_DIR, config.DEBUG_DIR, config.OUT_DIR = (
            project.raw_dir, project.cache_dir, project.debug_dir, project.out_dir)
        config.REG_SCALE = project.registration.reg_scale
    allowed = project.layer_names if project else tuple(config.LAYERS)
    if args.layer != "all" and args.layer not in allowed:
        parser.error(f"--layer must be one of {list(allowed)}, 'all', got {args.layer!r}")
    targets = allowed if args.layer == "all" else [args.layer]
    for name in targets:
        register_layer(name, per_segment_cx=args.per_segment_cx, centers_json=args.centers_json, project=project)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
