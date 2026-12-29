from __future__ import annotations

import argparse
import numpy as np
import config
from common import load_json
import track_and_decode_full as td


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--layer", choices=["outer", "middle"], default="outer")
    p.add_argument("--reg", default="registration_global.json")
    args = p.parse_args()

    cache = config.CACHE_DIR / args.layer
    reg = load_json(cache / args.reg)
    frames = reg["frames"]
    f0, fl = frames[0], frames[-1]
    pitch = float(reg["median_pitch_px"])
    search_r = max(10, min(14, int(round(pitch * config.SEARCH_RADIUS_FRAC))))

    # 1. Direct f_last -> f0 check (no mat_fall involved)
    r0, m0 = td.unwrap_frame(np.load(f0["npy"]).astype(np.float32), f0)
    rl, ml = td.unwrap_frame(np.load(fl["npy"]).astype(np.float32), fl)
    g0, gl = -td.compute_sobel_x_clean(r0), -td.compute_sobel_x_clean(rl)
    seeds0 = td.detect_music_grooves_frame0(g0, m0, pitch)
    t0 = td.track_fixed_noncrossing(g0, m0, seeds0, r0.shape[0] // 2, search_r, pred_alpha=0.35)

    lc = reg["loop_closure"]
    dx_l20, dy_l20 = float(lc["dx_last_to_first"]), float(lc["dy_last_to_first"])
    v_tx = float(fl["tx"]) + dx_l20
    rev_len = int(round(float(fl["ty"]) + dy_l20))
    print(f"=== {args.layer} ({args.reg}): rev_len={rev_len}, fl.tx={fl['tx']:+.2f}, dx_l20={dx_l20:+.2f}, v_tx={v_tx:+.2f} ===")

    # Compare frame 0 rows [ov0..ov1] against frame last rows [ov0-dy_l20 .. ov1-dy_l20]
    y_seed_l = int(np.clip(round(0.5 * r0.shape[0] + dy_l20), 100, rl.shape[0] - 100))
    ok = np.isfinite(t0[:, int(np.clip(y_seed_l - dy_l20, 0, r0.shape[0] - 1))])
    t0_ok = t0[ok]
    seeds_l = np.clip(t0_ok[:, int(np.clip(y_seed_l - dy_l20, 0, r0.shape[0] - 1))] + dx_l20, 2.0, rl.shape[1] - 3.0)
    tl = td.track_fixed_noncrossing(gl, ml, seeds_l, y_seed_l, search_r, pred_alpha=0.35)

    ov0 = max(0, int(np.ceil(float(fl["ty"]))))
    ov1 = min(rev_len + r0.shape[0], int(np.floor(float(fl["ty"]) + rl.shape[0])))
    y_g = np.arange(ov0, ov1, dtype=np.float64)
    ys = np.arange(rl.shape[0], dtype=np.float64)
    d_direct = []
    for k in range(len(seeds_l)):
        a = np.interp(y_g - float(fl["ty"]), ys, tl[k] + float(fl["tx"]), left=np.nan, right=np.nan)
        b = np.interp(y_g - rev_len, np.arange(r0.shape[0]), t0_ok[k], left=np.nan, right=np.nan)
        m = np.isfinite(a) & np.isfinite(b)
        d_direct.append(float(np.median(a[m] - b[m])) if m.sum() >= 200 else np.nan)
    dd = np.array(d_direct)
    print(f"Direct (f_last+fl.tx - f0): med={np.nanmedian(dd):+.2f} px, MAD={1.4826*np.nanmedian(np.abs(dd-np.nanmedian(dd))):.2f} px")
    for k in range(0, len(dd), max(1, len(dd) // 10)):
        print(f"  k={k:3d} (x~{seeds0[ok][k]:6.1f}): direct_diff={dd[k]:+6.2f} px")

    # 2. Check full_matrix.npz against f0 and f_last
    if (cache / "full_matrix.npz").exists():
        d = np.load(cache / "full_matrix.npz")
        mf = d["mat_fall"].astype(np.float64)
        print(f"\nfull_matrix.npz: shape={mf.shape}, rev_len={int(d['rev_len'][0])}, v_tx={float(d['v_tx'][0]):+.2f}, dk_f={int(d['dk_f'][0])}")
        # Check whether mat_fall[:, rev_len:ov1] differs from t0 + v_tx for dk = -2..+2
        ov_m0 = max(0, int(d["rev_len"][0]))
        ov_m1 = min(mf.shape[1], ov_m0 + 4000)
        for dk in (-2, -1, 0, 1, 2):
            vals = []
            for k in range(mf.shape[0]):
                j = k + dk
                if not (0 <= j < mf.shape[0]):
                    continue
                a = mf[k, ov_m0:ov_m1]
                b = mf[j, : ov_m1 - ov_m0]
                m = np.isfinite(a) & np.isfinite(b)
                if m.sum() >= 250:
                    vals.append(float(np.median(a[m] - b[m])))
            if vals:
                va = np.array(vals)
                print(f"  mat dk={dk:+d}: med(a-b)={np.median(va):+6.2f} px | MAD={1.4826*np.median(np.abs(va-np.median(va))):5.2f} | "
                      f"p10={np.percentile(va,10):+6.2f} p90={np.percentile(va,90):+6.2f}")


if __name__ == "__main__":
    main()
