from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from common import load_json, save_json
import track_and_decode_full as td


def _segment_ids(frames: list[dict]) -> list[int]:
    sid = 0
    out = [0]
    for i in range(1, len(frames)):
        if abs(float(frames[i]["cy"]) - float(frames[i - 1]["cy"])) > 1.0:
            sid += 1
        out.append(sid)
    return out


def _unwrap_to_raw90(x: np.ndarray, y: np.ndarray, f: dict, h_rot: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact inverse of common.polar_unwrap_raw90 (scale=1.0, arange * step)."""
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


def collect_correspondences(layer: str, stride: int = 3) -> tuple[dict, list[dict], list[int]]:
    reg = load_json(config.CACHE_DIR / layer / "registration.json")
    frames = reg["frames"]
    seg_ids = _segment_ids(frames)
    pitch = float(reg["median_pitch_px"])
    search_r = max(10, min(14, int(round(pitch * config.SEARCH_RADIUS_FRAC))))

    # rot90(k=1) swaps raw (H_raw, W_raw) -> (W_raw, H_raw); registration frames have no
    # "shape" key (that lives in meta.json), so read it from the cached .npy header.
    _shape = np.load(frames[0]["npy"], mmap_mode="r").shape
    h_raw, w_raw = int(_shape[0]), int(_shape[1])
    h_rot, w_rot = w_raw, h_raw

    pairs: list[dict] = []
    pair_indices = [i for i in range(0, len(frames) - 1, stride) if seg_ids[i] == seg_ids[i + 1]]
    print(f"Sampling {len(pair_indices)} intra-segment pairs from '{layer}' (rot90={w_rot}x{h_rot})...")

    for pi in pair_indices:
        fa, fb = frames[pi], frames[pi + 1]
        ra, ma = td.unwrap_frame(np.load(fa["npy"]).astype(np.float32), fa)
        rb, mb = td.unwrap_frame(np.load(fb["npy"]).astype(np.float32), fb)
        ga = -td.compute_sobel_x_clean(ra)
        gb = -td.compute_sobel_x_clean(rb)

        # Use clean capped+closed coarse tracks when available in track_and_decode_full
        if hasattr(td, "compute_capped_closed"):
            g_c_a = -td.compute_sobel_x_clean(td.compute_capped_closed(ra, td.RISE_CAP, td.CLOSE_W))
            g_c_b = -td.compute_sobel_x_clean(td.compute_capped_closed(rb, td.RISE_CAP, td.CLOSE_W))
            use_ref = True
        else:
            g_c_a, g_c_b, use_ref = ga, gb, False

        seeds = td.detect_music_grooves_frame0(ga, ma, pitch)
        # Skip innermost loud/chaotic grooves so outliers cannot bias distortion fit
        seeds = seeds[len(seeds) // 5 :]
        kw = {"refine_grad": ga, "refine_r": 2} if use_ref else {}
        la = td.track_fixed_noncrossing(g_c_a, ma, seeds, ra.shape[0] // 2, search_r, **kw)

        ty_rel = float(fb["ty"] - fa["ty"])
        tx_rel = float(fb["tx"] - fa["tx"])
        ov0 = max(0, int(np.ceil(ty_rel + 150)))
        ov1 = min(ra.shape[0], int(np.floor(ty_rel + rb.shape[0] - 150)))
        if ov1 - ov0 < 900:
            continue
        ym_a = (ov0 + ov1) // 2
        ok_seed = np.isfinite(la[:, ym_a])
        if ok_seed.sum() < 15:
            continue
        la_ok = la[ok_seed]
        seeds_b = np.clip(la_ok[:, ym_a] - tx_rel, 2.0, rb.shape[1] - 3.0)
        kw_b = {"refine_grad": gb, "refine_r": 2} if use_ref else {}
        lb = td.track_fixed_noncrossing(g_c_b, mb, seeds_b, int(round(ym_a - ty_rel)), search_r, **kw_b)

        y_grid = np.arange(ov0, ov1, dtype=np.float64)
        y_src = np.arange(rb.shape[0], dtype=np.float64)
        n_chunks = 5
        edges = np.linspace(0, ov1 - ov0, n_chunks + 1, dtype=int)

        xas, yas, xbs, ybs = [], [], [], []
        for g_idx in range(0, len(seeds_b), 2):
            a_s = la_ok[g_idx, ov0:ov1]
            b_s = np.interp(y_grid - ty_rel, y_src, lb[g_idx] + tx_rel, left=np.nan, right=np.nan)
            for ci in range(n_chunks):
                s0, s1 = int(edges[ci]), int(edges[ci + 1])
                ac, bc = a_s[s0:s1], b_s[s0:s1]
                mc = np.isfinite(ac) & np.isfinite(bc)
                if mc.sum() < 220:
                    continue
                lag = td.find_subpixel_lag(ac, bc, max_lag=16)
                if abs(lag) >= 15.0:
                    continue
                y_sub = y_grid[s0:s1]
                b_al = np.interp(y_sub - ty_rel - lag, y_src, lb[g_idx], left=np.nan, right=np.nan)
                m2 = np.isfinite(ac) & np.isfinite(b_al)
                if m2.sum() < 180:
                    continue
                xa = float(np.median(ac[m2]))
                xb = float(np.median(b_al[m2]))
                ya = float(np.median(y_sub[m2]))
                yb = ya - ty_rel - lag
                xas.append(xa)
                yas.append(ya)
                xbs.append(xb)
                ybs.append(yb)

        if len(xas) >= 30:
            ua, va = _unwrap_to_raw90(np.array(xas), np.array(yas), fa, h_rot)
            ub, vb = _unwrap_to_raw90(np.array(xbs), np.array(ybs), fb, h_rot)
            pairs.append({
                "seg": seg_ids[pi],
                "label": f"{pi:02d}->{pi+1:02d}",
                "ua": ua, "va": va, "ub": ub, "vb": vb,
                "ya": np.array(yas), "xa": np.array(xas),
                "dr_init": float(fb["tx"] - fa["tx"]),
                "dth_init": float(ty_rel / float(fa["r_ref"])),
            })
            print(f"  pair {pi:02d}->{pi+1:02d} (seg {seg_ids[pi]}): {len(xas)} pts")

    meta = {"h_rot": h_rot, "w_rot": w_rot, "r_ref": float(reg["r_ref"]),
            "cx_init": [float(frames[seg_ids.index(s)]["cx"]) for s in sorted(set(seg_ids))],
            "cy_init": [float(frames[seg_ids.index(s)]["cy"]) for s in sorted(set(seg_ids))]}
    return meta, pairs, sorted(set(seg_ids))


def fit_model(meta: dict, pairs: list[dict], segs: list[int], fit_center: bool, fit_k1: bool, fit_k2: bool):
    u0, v0 = meta["w_rot"] * 0.5, meta["h_rot"] * 0.5
    r_norm = float(np.hypot(u0, v0))
    r_ref = meta["r_ref"]
    n_s, n_p = len(segs), len(pairs)
    s_map = {s: i for i, s in enumerate(segs)}

    # Parameter vector: [k1, k2, cx_0..cx_{n_s-1}, cy_0..cy_{n_s-1}, dr_0..dr_{n_p-1}, dth_0..dth_{n_p-1}]
    p0 = np.concatenate([
        [0.0, 0.0],
        meta["cx_init"],
        meta["cy_init"],
        [pr["dr_init"] for pr in pairs],
        [-pr["dth_init"] for pr in pairs],
    ])
    active = np.zeros_like(p0, dtype=bool)
    active[0] = fit_k1
    active[1] = fit_k2
    if fit_center:
        active[2 : 2 + n_s] = True
        active[2 + n_s : 2 + 2 * n_s] = True
    active[2 + 2 * n_s :] = True  # per-pair (dr, dth) always free

    def unpack(vec: np.ndarray) -> np.ndarray:
        full = p0.copy()
        full[active] = vec
        return full

    def resid_all(full: np.ndarray, split: bool = False):
        k1, k2 = float(full[0]), float(full[1])
        cxs = full[2 : 2 + n_s]
        cys = full[2 + n_s : 2 + 2 * n_s]
        drs = full[2 + 2 * n_s : 2 + 2 * n_s + n_p]
        dths = full[2 + 2 * n_s + n_p :]
        rr_list, rt_list = [], []
        for idx, pr in enumerate(pairs):
            si = s_map[pr["seg"]]
            cx, cy = cxs[si], cys[si]
            ua, va = _undistort_radial(pr["ua"], pr["va"], k1, k2, u0, v0, r_norm)
            ub, vb = _undistort_radial(pr["ub"], pr["vb"], k1, k2, u0, v0, r_norm)
            ra = np.hypot(ua - cx, va - cy)
            rb = np.hypot(ub - cx, vb - cy)
            ta = np.arctan2(va - cy, ua - cx)
            tb = np.arctan2(vb - cy, ub - cx)
            rr_list.append(ra - rb - drs[idx])
            rt_list.append(r_ref * ((tb - ta - dths[idx] + np.pi) % (2.0 * np.pi) - np.pi))
        if split:
            return np.concatenate(rr_list), np.concatenate(rt_list)
        reg_cy = 0.01 * (cys - np.array(meta["cy_init"])) if fit_center else np.zeros(0)
        return np.concatenate(rr_list + rt_list + [reg_cy])

    res = least_squares(lambda v: resid_all(unpack(v)), p0[active], loss="soft_l1", f_scale=0.5, x_scale="jac")
    full = unpack(res.x)
    dr_res, dt_res = resid_all(full, split=True)
    return {
        "k1": float(full[0]),
        "k2": float(full[1]),
        "cxs": [float(v) for v in full[2 : 2 + n_s]],
        "cys": [float(v) for v in full[2 + n_s : 2 + 2 * n_s]],
        "rad_rms": float(np.sqrt(np.mean(dr_res ** 2))),
        "rad_mad": float(1.4826 * np.median(np.abs(dr_res))),
        "tan_rms": float(np.sqrt(np.mean(dt_res ** 2))),
        "tan_mad": float(1.4826 * np.median(np.abs(dt_res))),
        "dr_res": dr_res,
        "dt_res": dt_res,
    }


def diagnose_warp_models(meta: dict, pairs: list[dict], cxs: list[float], cys: list[float], segs: list[int]) -> None:
    """Compare per-pair rigid vs similarity (warp/breathing) vs affine vs homography (camera tilt)."""
    u0, v0 = meta["w_rot"] * 0.5, meta["h_rot"] * 0.5
    r_ref = meta["r_ref"]
    s_map = {s: i for i, s in enumerate(segs)}
    buckets = {m: ([], []) for m in ("rigid", "similarity", "affine", "homography")}
    scales = []

    for pr in pairs:
        si = s_map[pr["seg"]]
        cx, cy = cxs[si], cys[si]
        src = np.column_stack([pr["ua"] - u0, pr["va"] - v0]).astype(np.float64)
        dst = np.column_stack([pr["ub"] - u0, pr["vb"] - v0]).astype(np.float64)

        def _push(name: str, pred_uv_centered: np.ndarray) -> None:
            pu, pv = pred_uv_centered[:, 0] + u0, pred_uv_centered[:, 1] + v0
            rp = np.hypot(pu - cx, pv - cy)
            rb = np.hypot(pr["ub"] - cx, pr["vb"] - cy)
            tp = np.arctan2(pv - cy, pu - cx)
            tb = np.arctan2(pr["vb"] - cy, pr["ub"] - cx)
            buckets[name][0].append(rp - rb)
            buckets[name][1].append(r_ref * ((tp - tb + np.pi) % (2.0 * np.pi) - np.pi))

        # 1. Rigid (3 DOF)
        dth0 = -pr["dth_init"]
        c0, s0 = np.cos(dth0), np.sin(dth0)
        r0 = np.array([[c0, -s0], [s0, c0]])
        t0 = np.median(dst - src @ r0.T, axis=0)
        def _res_rig(q):
            c, s = np.cos(q[0]), np.sin(q[0])
            return (src @ np.array([[c, s], [-s, c]]) + q[1:] - dst).ravel()
        qr = least_squares(_res_rig, [dth0, t0[0], t0[1]], x_scale="jac", loss="soft_l1", f_scale=0.5).x
        cr, sr = np.cos(qr[0]), np.sin(qr[0])
        _push("rigid", src @ np.array([[cr, sr], [-sr, cr]]) + qr[1:])

        # 2. Similarity (4 DOF: catches record warp / 1:1 macro distance change)
        Ms, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        if Ms is not None:
            scales.append(float(np.hypot(Ms[0, 0], Ms[1, 0])))
            _push("similarity", src @ Ms[:, :2].T + Ms[:, 2])

        # 3. Affine (6 DOF: catches anisotropic scale / shear)
        Ma, _ = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        if Ma is not None:
            _push("affine", src @ Ma[:, :2].T + Ma[:, 2])

        # 4. Homography (8 DOF: catches perspective keystone / camera not square to record)
        H, _ = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        if H is not None:
            ph = np.column_stack([src, np.ones(len(src))]) @ H.T
            _push("homography", ph[:, :2] / ph[:, 2:3])

    print("\n=== Per-pair Warp Diagnostics (separating warp/tilt from lens distortion) ===")
    print(f"{'Model':<14} | {'rad RMS':>8} | {'rad MAD':>8} | {'tan RMS':>8} | {'tan MAD':>8}")
    print("-" * 58)
    for name in ("rigid", "similarity", "affine", "homography"):
        if not buckets[name][0]:
            continue
        rr = np.concatenate(buckets[name][0])
        tt = np.concatenate(buckets[name][1])
        print(f"{name:<14} | {np.sqrt(np.mean(rr**2)):7.3f}  | {1.4826*np.median(np.abs(rr)):7.3f}  | "
              f"{np.sqrt(np.mean(tt**2)):7.3f}  | {1.4826*np.median(np.abs(tt)):7.3f}")
    if scales:
        print(f"Similarity scale range: min={min(scales):.5f}, med={np.median(scales):.5f}, max={max(scales):.5f} "
              f"(1% = 0.01000 -> ~{100*(max(scales)-min(scales)):.3f}% frame-to-frame scale swing)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--layer", choices=["outer", "middle"], default="outer")
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--save-centers", type=Path, default=None)
    args = p.parse_args()

    meta, pairs, segs = collect_correspondences(args.layer, stride=args.stride)
    if not pairs:
        raise RuntimeError("No valid overlap correspondences found.")

    models = [
        ("baseline (SIFT cx,cy, k=0)", False, False, False),
        ("fit (cx,cy) per seg, k=0", True, False, False),
        ("fit (cx,cy) + k1", True, True, False),
        ("fit (cx,cy) + k1 + k2", True, True, True),
    ]
    results = []
    print("\n=== Geometry & Lens Distortion Ablation ===")
    print(f"{'Model':<30} | {'rad RMS':>8} | {'rad MAD':>8} | {'tan RMS':>8} | {'tan MAD':>8} | {'k1 (%)':>8} | {'k2 (%)':>8}")
    print("-" * 96)
    for name, fc, fk1, fk2 in models:
        r = fit_model(meta, pairs, segs, fc, fk1, fk2)
        results.append((name, r))
        print(
            f"{name:<30} | {r['rad_rms']:7.3f}  | {r['rad_mad']:7.3f}  | "
            f"{r['tan_rms']:7.3f}  | {r['tan_mad']:7.3f}  | {100*r['k1']:+7.3f}% | {100*r['k2']:+7.3f}%"
        )

    best = results[1][1]  # (cx,cy) per seg, k=0 (k1 was negligible)
    diagnose_warp_models(meta, pairs, best["cxs"], best["cys"], segs)
    if args.save_centers is not None:
        save_json(args.save_centers, {"layer": args.layer, "segs": segs, "cxs": best["cxs"], "cys": best["cys"], "k1": best["k1"]})
        print(f"Saved {args.save_centers}")
    print("\nFitted centers (rot90 coords) vs initial SIFT:")
    for i, s in enumerate(segs):
        print(
            f"  seg {s}: cx {meta['cx_init'][i]:+.1f} -> {best['cxs'][i]:+.1f} "
            f"(d={best['cxs'][i] - meta['cx_init'][i]:+.1f} px) | "
            f"cy {meta['cy_init'][i]:+.1f} -> {best['cys'][i]:+.1f} "
            f"(d={best['cys'][i] - meta['cy_init'][i]:+.1f} px)"
        )
    corner_px = best["k1"] * 0.5 * meta["w_rot"]
    print(f"Estimated barrel/pincushion shift at horizontal corner: {corner_px:+.2f} px (k1={best['k1']:+.6f})")

    # Save histogram comparison
    out_dir = config.DEBUG_DIR / "viz"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, r in results[:3]:
        axes[0].hist(np.clip(r["dr_res"], -8, 8), bins=60, alpha=0.45, density=True, label=f"{name} (MAD={r['rad_mad']:.2f})")
        axes[1].hist(np.clip(r["dt_res"], -8, 8), bins=60, alpha=0.45, density=True, label=f"{name} (MAD={r['tan_mad']:.2f})")
    axes[0].set_title(f"{args.layer}: radial residual r_A - r_B (px)")
    axes[1].set_title(f"{args.layer}: tangential residual r_ref*(dth) (px)")
    for ax in axes:
        ax.set_xlabel("residual (px)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    out_png = out_dir / f"{args.layer}_distortion_ablation.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
