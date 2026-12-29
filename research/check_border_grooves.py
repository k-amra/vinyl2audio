from __future__ import annotations

import numpy as np
import cv2
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from common import load_json, polar_unwrap_raw90


def inspect_side(layer: str, side: str, strip_w: int = 200) -> None:
    reg = load_json(config.CACHE_DIR / layer / "registration.json")
    frames = reg["frames"]
    n = len(frames)
    idxs = sorted(set([0, n // 4, n // 2, (3 * n) // 4]))
    pitch = float(reg["median_pitch_px"])
    min_dist = max(12, int(round(pitch * 0.45)))

    raw0 = np.load(frames[0]["npy"], mmap_mode="r")
    w_rot = int(raw0.shape[0])  # rot90(k=1) width
    cx0 = float(frames[0]["cx"])

    # Unwrap with a tiny 4 px margin + k=5 erosion so we see what the 50/44 px margin hid
    # (polar_unwrap_raw90 mask erosion is fixed at k~=13*scale inside common.py)
    r_min_full = -cx0 + 4.0
    r_max_full = -cx0 + w_rot - 4.0
    r_ref = 0.5 * (r_min_full + r_max_full)
    old_r_min = float(reg["r_min"])
    old_r_max = float(reg["r_max"])

    fig, axes = plt.subplots(1, len(idxs), figsize=(4.2 * len(idxs), 7), sharey=True)
    axes = np.atleast_1d(axes)
    print(f"\n=== {layer} ({side} border, full width={w_rot} px, pitch~{pitch:.1f} px) ===")

    for ax, fi in zip(axes, idxs):
        f = frames[fi]
        raw = np.load(f["npy"]).astype(np.float32)
        unw, m = polar_unwrap_raw90(
            raw, float(f["cx"]), float(f["cy"]), r_min_full, r_max_full, r_ref,
            scale=1.0, interpolation=cv2.INTER_CUBIC,
            g1=float(f.get("g1", 0.0)), g2=float(f.get("g2", 0.0)),
        )
        h, w = unw.shape
        y0, y1 = int(h * 0.35), int(h * 0.65)
        if side == "left":
            c0, c1 = 0, min(w, strip_w)
            old_cut_x = (old_r_min - r_min_full) - c0
            detect_cut_x = old_cut_x + 20.0
        else:
            c0, c1 = max(0, w - strip_w), w
            old_cut_x = (old_r_max - r_min_full) - c0
            detect_cut_x = old_cut_x - 20.0

        crop = unw[y0:y1, c0:c1]
        mc = m[y0:y1, c0:c1] > 127
        # Detect falling-edge groove peaks inside the discarded zone (beyond detect_cut_x)
        blurred = cv2.GaussianBlur(unw[:, c0:c1], (0, 0), sigmaX=1.2, sigmaY=0.7)
        gx_neg = -cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=5)[y0:y1]
        with np.errstate(all="ignore"):
            prof = np.nanmedian(np.where(mc, gx_neg, np.nan), axis=0)
        prof = np.nan_to_num(prof, nan=0.0)
        valid_col = mc.mean(axis=0) > 0.5
        prom = max(float(np.std(prof[valid_col])) * 0.85, 1e-4) if np.any(valid_col) else 1e9
        peaks, _ = signal.find_peaks(prof, prominence=prom, distance=min_dist)
        peaks = peaks[valid_col[peaks]]
        if side == "left":
            extra = peaks[peaks < old_cut_x]
            extra_det = peaks[(peaks >= old_cut_x) & (peaks < detect_cut_x)]
        else:
            extra = peaks[peaks > old_cut_x]
            extra_det = peaks[(peaks <= old_cut_x) & (peaks > detect_cut_x)]

        print(f"  frame {fi:02d} ({f['name']}, tx={f['tx']:+.1f}): "
              f"in 50/44px margin={len(extra)} peaks, in detect 20px guard={len(extra_det)} peaks "
              f"(valid cols in margin: {int(np.sum(valid_col[:int(old_cut_x)])) if side=='left' else int(np.sum(valid_col[int(old_cut_x):]))} px)")

        vis = np.clip((crop - 0.1) / 0.85, 0, 1)
        ax.imshow(vis, cmap="gray", aspect="auto")
        ax.axvline(old_cut_x, color="red", ls="--", lw=1.2, label="old r_min/r_max")
        ax.axvline(detect_cut_x, color="cyan", ls=":", lw=1.2, label="old detect guard")
        for pk in extra:
            ax.axvline(float(pk), color="lime", lw=0.7, alpha=0.8)
        ax.set_title(f"f{fi:02d} (tx={f['tx']:+.0f})\n+{len(extra)} margin / +{len(extra_det)} guard")
        ax.set_xlabel("px (crop)")
        if fi == idxs[0]:
            ax.set_ylabel("rows (35%-65% height)")
            ax.legend(fontsize=7, loc="upper right")

    fig.suptitle(f"{layer} {side} border: lime = extra groove peaks hidden past old r_min/r_max (red dashed)")
    fig.tight_layout()
    out_dir = config.DEBUG_DIR / "viz"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"borders_{layer}_{side}.png"
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"  Saved {out_path}")


if __name__ == "__main__":
    inspect_side("outer", "left", strip_w=200)
    inspect_side("middle", "right", strip_w=200)
