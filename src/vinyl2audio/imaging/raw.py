"""Raw photo loading: ARW discovery/loading (linear) and flat-field normalization."""
from __future__ import annotations

import fnmatch
import re
from pathlib import Path

import cv2
import numpy as np
import rawpy


def find_photos_by_glob(raw_dir: Path, pattern: str) -> list[Path]:
    """Case-insensitive glob match relative to raw_dir (flat '*.ARW' or 'outer/*.ARW')."""
    pat_parts = tuple(part.lower() for part in Path(pattern.replace("\\", "/")).parts)
    norm_pat = "/".join(pat_parts)
    if len(pat_parts) == 1 and pat_parts[0] != "**":
        return sorted(
            p for p in raw_dir.iterdir()
            if p.is_file() and fnmatch.fnmatchcase(p.name.lower(), norm_pat)
        )
    has_globstar = "**" in pat_parts
    hits: list[Path] = []
    for p in raw_dir.rglob("*"):
        if not p.is_file():
            continue
        rel_parts = tuple(part.lower() for part in p.relative_to(raw_dir).parts)
        if has_globstar:
            if fnmatch.fnmatchcase("/".join(rel_parts), norm_pat):
                hits.append(p)
        elif len(rel_parts) == len(pat_parts) and all(
            fnmatch.fnmatchcase(rp, pp) for rp, pp in zip(rel_parts, pat_parts)
        ):
            hits.append(p)
    return sorted(hits)


def find_layer_arws(raw_dir: Path, start_num: int, end_num: int) -> list[Path]:
    """Return sorted .ARW files matching DSC{num}.ARW in [start_num, end_num]."""
    pattern = re.compile(r"^DSC0*(\d+)\.arw$", re.IGNORECASE)
    found: list[tuple[int, Path]] = []
    for p in raw_dir.iterdir():
        if not p.is_file():
            continue
        m = pattern.match(p.name)
        if not m:
            continue
        num = int(m.group(1))
        if start_num <= num <= end_num:
            found.append((num, p))
    found.sort(key=lambda item: item[0])
    return [p for _, p in found]


def load_arw_linear(path: Path, channel: str = "green", demosaic: str = "linear") -> tuple[np.ndarray, float]:
    """Load Sony .ARW in linear space with fixed unflipped sensor orientation."""
    algo = getattr(rawpy.DemosaicAlgorithm, demosaic.upper(), None)
    if algo is None:
        raise ValueError(f"Unsupported rawpy.DemosaicAlgorithm: {demosaic!r}")
    with rawpy.imread(str(path)) as raw:
        raw_vis = raw.raw_image_visible
        white_level = float(getattr(raw, "white_level", 16383))
        clip_pct = 100.0 * float(np.mean(raw_vis >= white_level * 0.995))
        rgb = raw.postprocess(
            gamma=(1, 1),
            no_auto_bright=True,
            output_bps=16,
            use_camera_wb=False,
            user_wb=[1, 1, 1, 1],
            user_flip=0,  # ignore EXIF orientation tags for consistency
            demosaic_algorithm=algo,
        )
    if channel == "green":
        img = rgb[:, :, 1].astype(np.float32) / 65535.0
    else:
        img = (
            0.2126 * rgb[:, :, 0]
            + 0.7152 * rgb[:, :, 1]
            + 0.0722 * rgb[:, :, 2]
        ).astype(np.float32) / 65535.0
    return img, clip_pct


def flatfield_normalize(img: np.ndarray, sigma: float = 140.0, clip_max: float | None = 8.0) -> np.ndarray:
    """Remove slow uneven illumination while keeping groove edges crisp."""
    small = cv2.resize(img, (0, 0), fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
    s = max(3.0, sigma * 0.125)
    bg_small = cv2.GaussianBlur(small, (0, 0), sigmaX=s, sigmaY=s)
    bg = cv2.resize(bg_small, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    floor = max(float(np.percentile(bg, 5)) * 0.5, 1e-4)
    norm = img / np.maximum(bg, floor)
    # Robustly normalize median to ~0.5 without flattening groove highlights
    med = float(np.median(norm))
    if med > 1e-6:
        norm = norm * (0.5 / med)
    if clip_max is not None:
        return np.clip(norm, 0.0, float(clip_max)).astype(np.float32)
    return np.maximum(norm, 0.0).astype(np.float32)
