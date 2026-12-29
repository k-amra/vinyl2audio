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
from common import load_json, make_polar_y_feature, polar_unwrap_raw90


def _segment_ids(frames: list[dict]) -> list[int]:
    sid = 0
    out = [0]
    for i in range(1, len(frames)):
        if abs(float(frames[i]["cy"]) - float(frames[i - 1]["cy"])) > 1.0:
            sid += 1
        out.append(sid)
    return out


def _wide_match_pair(
    fa: dict,
    fb: dict,
    r_min: float,
    r_max: float,
    r_ref: float,
    g1: float,
    g2: float,
    scale: float = 0.25,
) -> tuple[float, float, float]:
    """Wide template match on tilt-rectified polar Y features (handles +/-120 px cross-segment jumps)."""
    ia = np.load(fa["npy"]).astype(np.float32)
    ib = np.load(fb["npy"]).astype(np.float32)
    ua, ma = polar_unwrap_raw90(ia, float(fa["cx"]), float(fa["cy"]), r_min, r_max, r_ref,
                                scale=scale, interpolation=cv2.INTER_LINEAR, g1=g1, g2=g2)
    ub, mb = polar_unwrap_raw90(ib, float(fb["cx"]), float(fb["cy"]), r_min, r_max, r_ref,
                                scale=scale, interpolation=cv2.INTER_LINEAR, g1=g1, g2=g2)
    fa_f = make_polar_y_feature(ua, ma, blur_y=25)
    fb_f = make_polar_y_feature(ub, mb, blur_y=25)

    ha, wa = fa_f.shape
    hb, wb = fb_f.shape
    # Use a wide radial strip from the top half of B, search bottom half of A
    pw = int(wb * 0.72)
    ph = min(int(hb * 0.25), 260)
    px_b = (wb - pw) // 2
    best = (-1.0, 0.0, 0.0)
    for pyf in (0.06, 0.14, 0.22):
        py_b = int(hb * pyf)
        if py_b + ph >= hb:
            continue
        if np.mean(mb[py_b : py_b + ph, px_b : px_b + pw] > 127) < 0.85:
            continue
        tpl = fb_f[py_b : py_b + ph, px_b : px_b + pw]
        res = cv2.matchTemplate(fa_f, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_v, _, (mx, my) = cv2.minMaxLoc(res)
        if np.mean(ma[my : my + ph, mx : mx + pw] > 127) >= 0.80 and max_v > best[0]:
            best = (float(max_v), (mx - px_b) / scale, (my - py_b) / scale)
    return best[1], best[2], best[0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--layer", choices=["outer", "middle"], default="middle")
    p.add_argument("--geom", type=Path, default=None, help="Optional fitted_geom_fixcy.json for wide cross-seg rematch")
    args = p.parse_args()

    cache = config.CACHE_DIR / args.layer
    reg = load_json(cache / "registration.json")
    frames = reg["frames"]
    n = len(frames)
    segs = _segment_ids(frames)
    seg_boundaries = [i for i in range(1, n) if segs[i] != segs[i - 1]]

    rev_est = float(reg["loop_closure"].get("rev_length_px") or reg["expected_rev_px"])
    tys = np.array([float(f["ty"]) for f in frames])
    txs = np.array([float(f["tx"]) for f in frames])
    dxs = np.array([float(f["dx_from_prev"]) for f in frames])
    thetas = 2.0 * np.pi * (tys / rev_est)

    # Fit spindle eccentricity [ex, ey] from CLEAN intra-segment dx_i only
    rows_A, rows_b, used_idx = [], [], []
    for i in range(n - 1):
        if segs[i] != segs[i + 1]:
            continue
        if abs(dxs[i + 1]) > 10.0:
            continue
        rows_A.append([np.cos(thetas[i + 1]) - np.cos(thetas[i]),
                       np.sin(thetas[i + 1]) - np.sin(thetas[i])])
        rows_b.append(dxs[i + 1])
        used_idx.append(i + 1)

    A = np.array(rows_A, dtype=np.float64)
    b = np.array(rows_b, dtype=np.float64)
    res = least_squares(lambda q: A @ q - b, [0.0, 0.0], loss="soft_l1", f_scale=1.0)
    ex, ey = float(res.x[0]), float(res.x[1])
    amp = float(np.hypot(ex, ey))
    tx_orb = ex * (np.cos(thetas) - np.cos(thetas[0])) + ey * (np.sin(thetas) - np.sin(thetas[0]))
    dx_res = b - A @ res.x

    print(f"\n=== {args.layer}: Eccentricity orbit fit ({len(used_idx)} intra-seg pairs, seg jumps={seg_boundaries}) ===")
    print(f"  ex={ex:+.1f} px, ey={ey:+.1f} px -> orbit amp={amp:.1f} px ({amp*2:.1f} px p-p, {amp*3.92:.0f} um radius play)")
    print(f"  intra-seg dx residual MAD = {1.4826 * np.median(np.abs(dx_res)):.2f} px")
    for s_id in sorted(set(segs)):
        s_i = [i for i in range(n - 1) if segs[i] == s_id and segs[i + 1] == s_id]
        if s_i:
            sr = [dxs[i + 1] - (tx_orb[i + 1] - tx_orb[i]) for i in s_i]
            print(f"  seg {s_id} (frames {s_i[0]}..{s_i[-1]+1}): mean(dx - orb)={np.mean(sr):+.2f} px/frame, MAD={1.4826*np.median(np.abs(sr)):.2f} px")

    print("\n=== Cross-segment & Loop seams (measured vs eccentricity orbit) ===")
    for bi in seg_boundaries:
        dx_orb = tx_orb[bi] - tx_orb[bi - 1]
        print(f"  f{bi-1:02d}->f{bi:02d} (cy {frames[bi-1]['cy']:+.0f}->{frames[bi]['cy']:+.0f}): "
              f"meas dx={dxs[bi]:+.2f}, dy={frames[bi]['dy_from_prev']:+.1f}, fine={frames[bi]['fine_cc']:.3f} | "
              f"orbit dx={dx_orb:+.2f} | diff={dxs[bi]-dx_orb:+.2f} px")
    lc = reg["loop_closure"]
    dx_orb_loop = 0.0 - tx_orb[-1]
    print(f"  LOOP f{n-1:02d}->f00: meas dx={lc['dx_last_to_first']:+.2f}, v_tx={lc['virtual_first_tx']:+.2f} | "
          f"orbit dx={dx_orb_loop:+.2f} | diff={lc['dx_last_to_first']-dx_orb_loop:+.2f} px")

    # Optional tilt-rectified wide rematch on every cross-segment seam + loop
    if args.geom is not None and args.geom.exists():
        cal = load_json(args.geom)
        g1, g2 = float(cal["g1"]), float(cal["g2"])
        w_rot = float(np.load(frames[0]["npy"], mmap_mode="r").shape[0])
        r_min = -min(float(c) for c in cal["cxs"]) + 50.0
        r_max = -max(float(c) for c in cal["cxs"]) + w_rot - 44.0
        r_ref = 0.5 * (r_min + r_max)
        print(f"\n=== Wide tilt-rectified rematch ({args.geom.name}: g1={g1:+.5f}, g2={g2:+.5f}) ===")
        for bi in seg_boundaries + [n]:
            ia = bi - 1
            ib = 0 if bi == n else bi
            fa = {**frames[ia], "cx": cal["cxs"][segs[ia]], "cy": cal["cys"][segs[ia]]}
            fb = {**frames[ib], "cx": cal["cxs"][segs[ib]], "cy": cal["cys"][segs[ib]]}
            dx_w, dy_w, ncc_w = _wide_match_pair(fa, fb, r_min, r_max, r_ref, g1, g2)
            print(f"  f{ia:02d}->f{ib:02d}: wide dx={dx_w:+.2f}, dy={dy_w:+.1f}, ncc={ncc_w:.3f}")

    # Plot measured tx vs pure eccentricity orbit
    out_dir = config.DEBUG_DIR / "viz"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(np.arange(n), txs, "-o", ms=4, lw=1.4, label="registered tx (px)")
    ax.plot(np.arange(n), tx_orb, "--s", ms=3, lw=1.2, label=f"intra-seg orbit fit (amp={amp:.1f} px)")
    for bi in seg_boundaries:
        ax.axvline(bi, color="red", ls=":", lw=1.1, label=f"seg jump f{bi:02d}")
    ax.set_title(f"{args.layer}: tx(frame) vs spindle eccentricity orbit")
    ax.set_xlabel("Frame index")
    ax.set_ylabel("tx (px)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_png = out_dir / f"{args.layer}_tx_orbit.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"\nSaved {out_png}")


if __name__ == "__main__":
    main()
