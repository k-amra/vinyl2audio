from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt

from vinyl2audio import legacy_config as config
from vinyl2audio.settings import default_project_path, load_project
from vinyl2audio.imaging.raw import find_layer_arws, flatfield_normalize, load_arw_linear
from vinyl2audio.imaging.unwrap import estimate_groove_angle_deg, estimate_pitch_px, rotate_full
from vinyl2audio.io import load_json, save_json


import logging

log = logging.getLogger(__name__)


def preprocess_layer(
    layer_name: str, start_num: int, end_num: int, force: bool = False,
    arws: list[Path] | None = None,
) -> None:
    if arws is None:
        arws = find_layer_arws(config.RAW_DIR, start_num, end_num)
    if not arws:
        log.info(f"[{layer_name}] No .ARW files found in {config.RAW_DIR} for range {start_num}-{end_num}.")
        return

    layer_cache = config.CACHE_DIR / layer_name
    frames_dir = layer_cache / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    config.DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    log.info(f"\n=== Preprocessing layer '{layer_name}': {len(arws)} frames ({arws[0].name} .. {arws[-1].name}) ===")
    meta_path = layer_cache / "meta.json"
    params = {
        "channel": config.USE_CHANNEL,
        "flatfield_sigma": float(config.FLATFIELD_SIGMA),
        "flatfield_clip": config.FLATFIELD_CLIP,
        "demosaic": config.DEMOSAIC,
        "dtype": "float32",
    }
    prev_params = load_json(meta_path).get("preprocess_params") if meta_path.exists() else None
    cache_valid = (not force) and (prev_params == params)
    if prev_params is not None and prev_params != params and not force:
        log.info(f"  Cache params changed ({prev_params} -> {params}); recomputing.")
    meta_frames = []
    thumbs = []

    for idx, arw in enumerate(arws):
        npy_path = frames_dir / f"{idx:03d}_{arw.stem}.npy"
        cached_arr = np.load(npy_path) if (npy_path.exists() and cache_valid) else None
        if cached_arr is not None and cached_arr.dtype == np.float32:
            arr = cached_arr
            raw_angle = estimate_groove_angle_deg(arr)
            rot, mask = rotate_full(arr, raw_angle, interpolation=cv2.INTER_LINEAR)
            pitch = estimate_pitch_px(rot, mask)
            clip_pct = -1.0
            shape = list(arr.shape)
            log.debug(f"  [{idx+1:02d}/{len(arws)}] {arw.name} (cached) angle={raw_angle:+.2f} deg, pitch~{pitch:.1f} px")
        else:
            img, clip_pct = load_arw_linear(arw, channel=config.USE_CHANNEL, demosaic=config.DEMOSAIC)
            img = flatfield_normalize(img, sigma=config.FLATFIELD_SIGMA, clip_max=config.FLATFIELD_CLIP)
            raw_angle = estimate_groove_angle_deg(img)
            rot, mask = rotate_full(img, raw_angle, interpolation=cv2.INTER_LINEAR)
            pitch = estimate_pitch_px(rot, mask)
            # Save raw unrotated flat-fielded frame so step 02 can apply ANY exact rotation without double resampling
            np.save(npy_path, img.astype(np.float32))
            shape = list(img.shape)
            arr = img
            log.debug(
                f"  [{idx+1:02d}/{len(arws)}] {arw.name} clip={clip_pct:.2f}% "
                f"angle={raw_angle:+.2f} deg pitch~{pitch:.1f} px"
            )

        meta_frames.append(
            {
                "idx": idx,
                "name": arw.name,
                "npy": str(npy_path),
                "shape": shape,
                "clip_pct": float(clip_pct),
                "canon_angle_deg": float(raw_angle),
                "est_pitch_px": float(pitch),
            }
        )

        # Save small rotated thumbnail for contact sheet
        th = cv2.resize(rot, (240, int(240 * rot.shape[0] / max(rot.shape[1], 1))), interpolation=cv2.INTER_AREA)
        thumbs.append((arw.stem, raw_angle, th))

    # Build contact sheet
    cols = 8
    rows = int(np.ceil(len(thumbs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.4))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (stem, ang, th) in enumerate(thumbs):
        ax = axes[k // cols, k % cols]
        vis = np.clip((th - 0.1) / 0.85, 0, 1)
        ax.imshow(vis, cmap="gray")
        ax.set_title(f"{k}:{stem}\n{ang:+.1f}°", fontsize=7)
    fig.suptitle(f"Layer '{layer_name}' canonicalized preview (grooves vertical mod 180°)")
    fig.tight_layout()
    thumb_path = config.DEBUG_DIR / f"{layer_name}_thumbs.png"
    fig.savefig(thumb_path, dpi=130)
    plt.close(fig)

    save_json(meta_path, {"layer": layer_name, "preprocess_params": params, "frames": meta_frames})
    log.info(f"Saved {layer_cache / 'meta.json'} and {thumb_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=None, help="project.toml (default: ./project.toml if present)")
    parser.add_argument("--layer", default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    proj_path = default_project_path(args.project)
    project = load_project(proj_path) if proj_path else None
    if project is not None:
        config.RAW_DIR, config.CACHE_DIR, config.DEBUG_DIR, config.OUT_DIR = (
            project.raw_dir, project.cache_dir, project.debug_dir, project.out_dir)
        config.USE_CHANNEL = project.preprocess.use_channel
        config.FLATFIELD_SIGMA = project.preprocess.flatfield_sigma
        config.FLATFIELD_CLIP = project.preprocess.flatfield_clip
        config.DEMOSAIC = project.preprocess.demosaic
    allowed = project.layer_names if project else tuple(config.LAYERS)
    if args.layer != "all" and args.layer not in allowed:
        parser.error(f"--layer must be one of {list(allowed)}, 'all', got {args.layer!r}")
    targets = allowed if args.layer == "all" else (args.layer,)
    for name in targets:
        if project is not None:
            spec = project.layer(name)
            arws = spec.discover(project)
            lo, hi = spec.frame_range if spec.frame_range is not None else (0, 0)
            preprocess_layer(name, lo, hi, force=args.force, arws=arws)
        else:
            lo, hi = config.LAYERS[name]
            preprocess_layer(name, lo, hi, force=args.force)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
