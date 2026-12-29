"""Build one aligned panoramic vinyl image from cached, registered frames.

Upgrades over the previous version:
  * applies tracking_report.json seam steps + full_matrix.npz rev_len and closes
    tiny residual loop-closure v_tx drift so the 0/360 seam has no step;
  * removes repeating intra-frame lamp/grazing-angle shading spokes in log space
    plus gentle damped overlap exposure matching;
  * exposes build_strip_float() so combine_layers.py works in linear float32
    instead of independently stretched 8-bit buffers;
  * downsamples in linear light (INTER_AREA), remaps with INTER_CUBIC and exact
    pixel-center wrap math, anti-aliases the disc border, and applies perceptual
    asinh tone mapping (--look vinyl) suited to unclipped flat-field frames.

build_strip / wrap_circular / save_image keep backwards-compatible signatures.
"""
from __future__ import annotations

import argparse
import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from vinyl2audio import legacy_config as config
from vinyl2audio.imaging.unwrap import unwrap_frame as _imaging_unwrap_frame
from vinyl2audio.io import load_json, load_registration_global, save_json
from vinyl2audio.registration.polar import subpixel_2d
from scipy.optimize import least_squares

CV_MAX_DIM = 32_766      # cv2.remap needs every side < SHRT_MAX (32767)
PAD = 16                 # spare canvas pixels around the placed frames
MIN_WEIGHT = 1e-4        # below this total weight a pixel counts as uncovered
BLOCK_ROWS = 4096        # rows per tone-mapping block
FOLD_CHUNK = 4096        # max rows per fold slice
TIFF_SUFFIXES = {".tif", ".tiff"}
TRACK_COLORS = {"mat_rise": (255, 255, 0), "mat_fall": (0, 165, 255)}  # BGR: cyan, orange


log = logging.getLogger(__name__)


@dataclass
class Mosaic:
    """Weighted frame sums on one canvas (premultiplied numerator + weight sum)."""

    acc: list[np.ndarray]
    wsum: list[np.ndarray]
    x0: int
    y0: int
    tx_ref: float = 0.0
    labels: list[tuple[float, str]] = field(default_factory=list)

    def covered_rows(self) -> np.ndarray:
        return np.max([w.max(axis=1) for w in self.wsum], axis=0) > MIN_WEIGHT


# --- Loading & tracking-shift sync --------------------------------------------

def load_registration(layer: str) -> dict:
    path, reg = load_registration_global(config.CACHE_DIR / layer)
    if reg.get("mode") != "polar_raw90":
        raise RuntimeError(f"Expected mode 'polar_raw90' in {path}, got {reg.get('mode')!r}.")
    if not reg.get("frames"):
        raise RuntimeError(f"No frames listed in {path}.")
    reg["_reg_path_name"] = path.name
    return reg


def apply_tracking_shifts(layer: str, reg: dict, close_loop_tx: bool = True) -> tuple[dict, float | None]:
    """Return a shallow-copied registration using tracking_report.json seam steps + full_matrix rev_len."""
    cache = config.CACHE_DIR / layer
    frames = [dict(f) for f in reg["frames"]]
    out = dict(reg)
    out["frames"] = frames

    tr_path = cache / "tracking_report.json"
    rev_override: float | None = None
    applied = False
    if tr_path.exists():
        tr = load_json(tr_path)
        steps = tr.get("seam_steps", [])
        same_reg = tr.get("registration_file", reg.get("_reg_path_name")) == reg.get("_reg_path_name")
        if same_reg and len(steps) == len(frames) and all(s.get("name") == f.get("name") for s, f in zip(steps, frames)):
            cum_dx = 0.0
            cum_dy = 0.0
            for f, s in zip(frames, steps):
                cum_dx += float(s.get("dx_step", 0.0))
                cum_dy += float(s.get("dy_step", 0.0))
                f["tx"] = float(f["tx"]) + cum_dx
                f["ty"] = float(f["ty"]) + cum_dy
            applied = True
            loop = dict(reg.get("loop_closure") or {})
            rev_override = float(frames[-1]["ty"] + float(loop.get("dy_last_to_first", 0.0)))
            log.info(f"  [sync] Applied tracking_report.json seam steps (final cum_dx={cum_dx:+.2f}, cum_dy={cum_dy:+.2f} px)")
        else:
            log.info(f"  [sync] Skipping stale/mismatched {tr_path.name}")

    npz_path = cache / "full_matrix.npz"
    if applied and npz_path.exists():
        with np.load(npz_path) as d:
            if "rev_len" in d:
                rev_override = float(d["rev_len"][0])

    # Distribute the full cumulative radial loop error linearly so 360->0 aligns cleanly
    # (true closed-loop sum must be 0 px, not a multiple of groove pitch)
    loop = reg.get("loop_closure") or {}
    if close_loop_tx and loop.get("closed") and frames:
        rev_est = rev_override or _rev_len(reg)
        pitch = float(reg.get("median_pitch_px", 25.0))
        if rev_est and rev_est > 100:
            v_tx = float(frames[-1]["tx"]) + float(loop.get("dx_last_to_first", 0.0))
            if abs(v_tx) <= max(80.0, 2.5 * pitch):
                if abs(v_tx) > 0.05:
                    for f in frames:
                        f["tx"] = float(f["tx"]) - v_tx * (float(f["ty"]) / rev_est)
                    log.info(f"  [sync] Closed residual loop radial drift (v_tx={v_tx:+.2f} px)")
            else:
                log.info(f"  [sync] Loop v_tx={v_tx:+.2f} px too large to distribute linearly; leaving untouched.")

    if rev_override is not None:
        lc = dict(out.get("loop_closure") or {})
        lc["rev_length_px"] = rev_override
        out["loop_closure"] = lc
    return out, rev_override


def _rev_len(reg: dict) -> float | None:
    rev = (reg.get("loop_closure") or {}).get("rev_length_px") or reg.get("expected_rev_px")
    return float(rev) if rev else None


def revolution_length(reg: dict) -> float:
    """Full-res rows per revolution: measured by loop closure if available, else expected."""
    rev = _rev_len(reg)
    if not rev:
        raise RuntimeError("registration_global.json has no revolution length, which --circular needs.")
    return rev


def _frame_npy_path(raw: str) -> Path:
    p = Path(raw)
    if p.exists():
        return p
    if not p.is_absolute():
        for base in (config.CACHE_DIR, config.CACHE_DIR.parent):
            cand = base / p
            if cand.exists():
                return cand
    if config.CACHE_DIR.is_dir():
        hits = sorted(config.CACHE_DIR.glob(f"*/frames/{p.name}"))
        if hits:
            return hits[0]
    return p


def _unwrap_loaded(f: dict, scale: float, interp: int, prefilter: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Load one frame and polar-unwrap it via the unified imaging unwrap."""
    raw = np.load(_frame_npy_path(f["npy"])).astype(np.float32, copy=False)
    return _imaging_unwrap_frame(raw, f, scale=scale, interpolation=interp, prefilter=prefilter)


# --- Illumination spoke removal -----------------------------------------------

def estimate_shading_map(reg: dict, scale: float, prefilter: bool = True) -> np.ndarray | None:
    """
    Estimate the repeating intra-frame grazing-angle lamp shading map L(y, x).
    Dividing each column in log space by its vertical median cancels the grooves,
    and taking the median across frames leaves only the fixed illumination pattern.
    """
    frames = reg["frames"]
    if len(frames) < 4:
        return None
    shade_scale = min(float(scale), 0.22)
    sample = frames[:: max(1, len(frames) // 24)]
    ratios: list[np.ndarray] = []
    ref_shape: tuple[int, int] | None = None

    for f in sample:
        img, mask = _unwrap_loaded(f, shade_scale, cv2.INTER_LINEAR, prefilter)
        if ref_shape is None:
            ref_shape = img.shape
        elif img.shape != ref_shape:
            img = cv2.resize(img, (ref_shape[1], ref_shape[0]), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (ref_shape[1], ref_shape[0]), interpolation=cv2.INTER_NEAREST)
        valid = mask > 127
        lg = np.log(np.maximum(img, 0.0) + 0.05)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            col_med = np.nanmedian(np.where(valid, lg, np.nan), axis=0)
        col_med = np.nan_to_num(col_med, nan=0.0)
        ratios.append(np.where(valid, lg - col_med[None, :], np.nan).astype(np.float32))

    stack = np.stack(ratios, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(stack, axis=0)
    ok = np.isfinite(med)
    if int(ok.sum()) < 1000:
        return None

    h_s, w_s = med.shape
    m0 = np.where(ok, med, 0.0).astype(np.float32)
    wt = ok.astype(np.float32)
    sx = max(3.0, w_s * 0.035)
    sy = max(3.0, h_s * 0.045)
    num = cv2.GaussianBlur(m0, (0, 0), sigmaX=sx, sigmaY=sy)
    den = cv2.GaussianBlur(wt, (0, 0), sigmaX=sx, sigmaY=sy)
    smooth = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 0.0)
    gain = np.exp(np.clip(smooth, -0.5, 0.5))
    col_g = np.median(gain, axis=0)
    gain /= np.maximum(col_g[None, :], 0.5)
    return np.clip(gain, 0.65, 1.55).astype(np.float32)


# --- Mosaic -------------------------------------------------------------------

def make_frame_weight(mask: np.ndarray, feather_frac: float) -> np.ndarray:
    """Smooth weight fading out at the top/bottom overlaps and at the mask/image edges."""
    h, w = mask.shape
    n = min(h // 2, max(8, int(h * feather_frac)))
    vy = np.ones(h, dtype=np.float32)
    if n > 0:
        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(n, dtype=np.float32) + 0.5) / n)
        vy[:n] = ramp
        vy[h - n:] = ramp[::-1]

    if mask.dtype == np.bool_:
        binary = mask.astype(np.uint8)
    elif np.issubdtype(mask.dtype, np.floating):
        binary = (mask > (127.0 if float(mask.max()) > 1.5 else 0.5)).astype(np.uint8)
    else:
        binary = (mask > 127).astype(np.uint8)

    inside = cv2.copyMakeBorder(binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(inside, cv2.DIST_L2, 3)[1:-1, 1:-1]
    edge = np.clip((dist - 2.0) / max(8.0, min(h, w) * 0.03), 0.0, 1.0)
    return (vy[:, None] * edge).astype(np.float32)


def accumulate_frames(
    reg: dict,
    scale: float,
    mode: str,
    y_range: tuple[int, int] | None,
    prefilter: bool = True,
    shade_fix: bool = True,
    exposure_match: bool = True,
) -> Mosaic:
    """Place each frame at its registered sub-pixel position and sum it with feathered weights."""
    frames = reg["frames"]
    n_layers = 2 if mode == "check" else 1
    # Slightly wider feather pushes weight off dimmer/blurrier frame top & bottom edges
    feather = 0.04 if mode == "check" else 0.28
    interp = cv2.INTER_CUBIC if scale >= 0.7 else cv2.INTER_LINEAR

    shade_map = estimate_shading_map(reg, scale, prefilter) if (shade_fix and mode != "check") else None
    if shade_map is not None:
        log.info(f"  [shade] Estimated 2D grazing-angle shading map (gain range {shade_map.min():.2f}..{shade_map.max():.2f})")

    first = _unwrap_loaded(frames[0], scale, interp, prefilter)
    fh0, fw0 = first[0].shape
    txs = np.array([f["tx"] for f in frames], dtype=np.float64) * scale
    tys = np.array([f["ty"] for f in frames], dtype=np.float64) * scale
    x0 = int(np.floor(txs.min())) - PAD
    x1 = int(np.ceil(txs.max() + fw0)) + PAD
    if y_range is None:
        y0 = int(np.floor(tys.min())) - PAD
        y1 = int(np.ceil(tys.max() + fh0)) + PAD
    else:
        y0 = int(np.floor(y_range[0] * scale))
        y1 = int(np.ceil(y_range[1] * scale))
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        raise ValueError("Empty canvas; check --y-range.")

    mb = 2 * n_layers * h * w * 4 / 1e6
    log.info(f"=== Building strip ({mode}, scale={scale:g}): {w}x{h} px, ~{mb:.0f} MB of buffers ===")
    m = Mosaic(
        acc=[np.zeros((h, w), np.float32) for _ in range(n_layers)],
        wsum=[np.zeros((h, w), np.float32) for _ in range(n_layers)],
        x0=x0, y0=y0, tx_ref=float(np.median(txs)),
    )

    placed = 0
    shade_cache: dict[tuple[int, int], np.ndarray] = {}
    for i, f in enumerate(frames):
        tx, ty = float(txs[i]), float(tys[i])
        if ty + fh0 + 100 < y0 or ty - 100 > y1:
            continue
        if i == 0 and first is not None:
            img, mask = first
            first = None
        else:
            img, mask = _unwrap_loaded(f, scale, interp, prefilter)
        fh, fw = img.shape

        if shade_map is not None:
            if (fh, fw) not in shade_cache:
                shade_cache[(fh, fw)] = cv2.resize(shade_map, (fw, fh), interpolation=cv2.INTER_LINEAR)
            sm = shade_cache[(fh, fw)]
            img = np.maximum((img + 0.05) / sm - 0.05, 0.0).astype(np.float32)

        weight = make_frame_weight(mask, feather)
        dx, dy = tx - x0, ty - y0
        left, top = max(0, int(np.floor(dx))), max(0, int(np.floor(dy)))
        right, bottom = min(w, int(np.ceil(dx + fw))), min(h, int(np.ceil(dy + fh)))
        if right <= left or bottom <= top:
            continue
        if dx + fw > w or (y_range is None and dy + fh > h):
            log.info(f"  WARNING: {f['name']} extends past the canvas and will be clipped.")

        shift = np.array([[1, 0, dx - left], [0, 1, dy - top]], dtype=np.float32)
        size = (right - left, bottom - top)
        img = cv2.warpAffine(img, shift, size, flags=interp,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        np.maximum(img, 0.0, out=img)
        weight = cv2.warpAffine(weight, shift, size, flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        roi = np.s_[top:bottom, left:right]

        # Gentle damped overlap exposure match (prevents flicker without cumulative drift)
        if exposure_match and mode != "check" and placed > 0:
            prev_w = m.wsum[0][roi]
            ov = (weight > 0.20) & (prev_w > 0.20)
            if int(ov.sum()) >= 5000:
                ref_vals = m.acc[0][roi][ov] / prev_w[ov]
                cur_vals = img[ov]
                ref_med = float(np.median(ref_vals))
                cur_med = float(np.median(cur_vals))
                if ref_med > 1e-4 and cur_med > 1e-4:
                    gain = float(np.clip((ref_med / cur_med) ** 0.5, 0.85, 1.18))
                    img *= gain

        img *= weight
        m.acc[i % n_layers][roi] += img
        m.wsum[i % n_layers][roi] += weight
        if mode == "check":
            m.labels.append((y0 + (top + bottom) / 2, f"{i:02d}:{Path(f['name']).stem}"))
        placed += 1
        log.info(f"  [{i + 1:02d}/{len(frames)}] placed {f['name']} at y={top}..{bottom}")

    first = None
    if placed == 0:
        raise RuntimeError("No frames fall inside the requested rows.")
    log.info(f"  Placed {placed} frames.")
    return m


def fold_chunks(h: int, y0: int, rev_f: float, rev_rows: int):
    """Yield (row, n, dst) pieces contiguous in both strip and ring."""
    row = 0
    while row < h:
        phase = (y0 + row) % rev_f
        dst = int(round(phase)) % rev_rows
        n = min(FOLD_CHUNK, h - row, max(1, int(np.ceil(rev_f - phase))), rev_rows - dst)
        yield row, n, dst
        row += n


def fold_revolution(m: Mosaic, rev_f: float) -> None:
    """Wrap the weighted sums onto [0, 2*pi). The frame feather becomes the seam cross-fade."""
    rev_rows = max(1, int(round(rev_f)))

    def fold(a: np.ndarray) -> np.ndarray:
        ring = np.zeros((rev_rows,) + a.shape[1:], dtype=np.float32)
        for row, n, dst in fold_chunks(a.shape[0], m.y0, rev_f, rev_rows):
            ring[dst:dst + n] += a[row:row + n]
        return ring

    m.acc = [fold(a) for a in m.acc]
    m.wsum = [fold(w) for w in m.wsum]
    m.y0 = 0
    gaps = int(np.count_nonzero(~m.covered_rows()))
    if gaps:
        log.info(f"  WARNING: {gaps} of {rev_rows} ring rows have no coverage; the disc will show a gap.")


def trim(m: Mosaic) -> None:
    """Crop empty rows and columns; x0/y0 stay consistent for overlays and the disc."""
    rows = np.flatnonzero(m.covered_rows())
    if rows.size == 0:
        return
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    col_ok = np.zeros(m.wsum[0].shape[1], dtype=bool)
    for wsum in m.wsum:
        col_ok |= (wsum[top:bottom] > MIN_WEIGHT).any(axis=0)
    cols = np.flatnonzero(col_ok)
    left, right = (int(cols[0]), int(cols[-1]) + 1) if cols.size else (0, m.wsum[0].shape[1])
    m.acc = [a[top:bottom, left:right] for a in m.acc]
    m.wsum = [w[top:bottom, left:right] for w in m.wsum]
    m.y0 += top
    m.x0 += left


# --- Tone mapping & Rendering -------------------------------------------------

def stretch_limits(layers: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, float]:
    """Shared 1 / 99.5 percentile range over the valid pixels of all layers."""
    samples = []
    for gray, valid in layers:
        sy = max(1, gray.shape[0] // 2000)
        sx = max(1, gray.shape[1] // 1000)
        vals = gray[::sy, ::sx][valid[::sy, ::sx]]
        if vals.size == 0:
            vals = gray[valid]
        if vals.size:
            samples.append(vals[np.isfinite(vals)])
    if not samples:
        return 0.0, 1.0
    vals = samples[0] if len(samples) == 1 else np.concatenate(samples)
    if vals.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(vals, [1.0, 99.5])
    lo, hi = float(lo), float(hi)
    return lo, (hi if hi > lo + 1e-6 else lo + 1.0)


def vinyl_tone_params(layers: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, float, float]:
    """Compute shared (lo, knee, inv_norm) for perceptual asinh vinyl tone mapping."""
    samples = []
    for gray, valid in layers:
        sy = max(1, gray.shape[0] // 2000)
        sx = max(1, gray.shape[1] // 1000)
        vals = gray[::sy, ::sx][valid[::sy, ::sx]]
        if vals.size == 0:
            vals = gray[valid]
        if vals.size:
            samples.append(vals[np.isfinite(vals)])
    if not samples:
        return 0.0, 1.0, 1.0 / float(np.arcsinh(1.0))
    vals = samples[0] if len(samples) == 1 else np.concatenate(samples)
    if vals.size == 0:
        return 0.0, 1.0, 1.0 / float(np.arcsinh(1.0))
    p2, p90, p_hi = (float(v) for v in np.percentile(vals, [2.0, 90.0, 99.8]))
    lo = max(0.0, p2)
    hi = max(p_hi, p90 + 1.0, lo + 1.5)
    knee = max(0.35 * (p90 - lo), 0.15)
    inv_norm = 1.0 / float(np.arcsinh((hi - lo) / knee))
    return lo, knee, inv_norm


def to_u8(gray: np.ndarray, valid: np.ndarray, lo: float, hi: float, bg: int = 0) -> np.ndarray:
    """Linear stretch to 8 bit in row blocks."""
    out = np.full(gray.shape, bg, dtype=np.uint8)
    gain = 255.0 / (hi - lo)
    vm = valid[..., None] if gray.ndim == 3 else valid
    for r0 in range(0, gray.shape[0], BLOCK_ROWS):
        sl = np.s_[r0:r0 + BLOCK_ROWS]
        block = (gray[sl] - lo) * gain
        np.clip(block, 0.0, 255.0, out=block)
        block += 0.5
        np.copyto(out[sl], block.astype(np.uint8), where=vm[sl])
    return out


def to_u8_vinyl(
    gray: np.ndarray, valid: np.ndarray, lo: float, knee: float, inv_norm: float, bg: int = 0
) -> np.ndarray:
    """Smooth asinh tone map: satin black land, silvery groove rings, soft glint rolloff."""
    out = np.full(gray.shape, bg, dtype=np.uint8)
    inv_knee = 1.0 / max(knee, 1e-6)
    scale = 255.0 * inv_norm
    for r0 in range(0, gray.shape[0], BLOCK_ROWS):
        sl = np.s_[r0:r0 + BLOCK_ROWS]
        blk = np.maximum(np.nan_to_num(gray[sl], nan=lo) - lo, 0.0)
        blk = np.arcsinh(blk * inv_knee) * scale
        np.clip(blk, 0.0, 255.0, out=blk)
        blk += 0.5
        np.copyto(out[sl], blk.astype(np.uint8), where=valid[sl])
    return out


def tone_map_to_u8(gray: np.ndarray, valid: np.ndarray, look: str = "vinyl", bg: int = 0) -> np.ndarray:
    if look == "linear":
        lo, hi = stretch_limits([(gray, valid)])
        return to_u8(gray, valid, lo, hi, bg=bg)
    lo, knee, inv_norm = vinyl_tone_params([(gray, valid)])
    return to_u8_vinyl(gray, valid, lo, knee, inv_norm, bg=bg)


def render(m: Mosaic, look: str = "vinyl") -> tuple[np.ndarray, np.ndarray]:
    """Normalize the weighted sums and tone-map to 8 bit. Returns (image, valid)."""
    layers = []
    for acc, wsum in zip(m.acc, m.wsum):
        valid = wsum > MIN_WEIGHT
        np.divide(acc, wsum, out=acc, where=valid)
        layers.append((acc, valid))
    m.wsum = []

    if look == "linear":
        lo, hi = stretch_limits(layers)
        map_fn = lambda g, v: to_u8(g, v, lo, hi)
    else:
        lo, knee, inv_norm = vinyl_tone_params(layers)
        map_fn = lambda g, v: to_u8_vinyl(g, v, lo, knee, inv_norm)

    images = []
    for i, (gray, valid) in enumerate(layers):
        images.append(map_fn(gray, valid))
        layers[i] = (None, valid)
        m.acc[i] = None
    ve = layers[0][1]
    if len(images) == 1:
        return images[0], ve

    vo = layers[1][1]
    even, odd = images
    green = np.where(ve, even, odd - (odd >> 2))
    magenta = np.where(vo, odd, even - (even >> 2))
    return cv2.merge([magenta, green, magenta]), ve | vo


# --- Overlays -----------------------------------------------------------------

def draw_tracks_overlay(
    canvas: np.ndarray, layer: str, scale: float, x0: int | float, y0: int,
    wrap_period: float | None = None,
) -> None:
    cache = config.CACHE_DIR / layer
    npz_path = cache / "full_matrix.npz"
    if not npz_path.exists():
        log.info(f"  [overlay] No tracking matrix found in {cache}; skipping.")
        return

    h = canvas.shape[0]
    step = max(1, round(2.0 / scale))
    with np.load(npz_path) as data:
        for key, color in TRACK_COLORS.items():
            if key not in data:
                continue
            mat = data[key]
            n_rows = mat.shape[1]
            if wrap_period:
                tops = [k * wrap_period for k in range(int(np.ceil(n_rows * scale / wrap_period)))]
            else:
                tops = [float(y0)]
            runs = []
            for top in tops:
                lo = max(0, int(np.floor(top / scale)))
                hi = min(n_rows, int(np.ceil((top + h) / scale)) + step)
                if hi <= lo:
                    continue
                rows = np.arange(lo, hi, step)
                ys = rows * scale - top
                for xs in mat[:, rows] * scale - x0:
                    edges = np.flatnonzero(np.diff(np.isfinite(xs), prepend=False, append=False))
                    for s, e in zip(edges[::2], edges[1::2]):
                        if e - s >= 2:
                            pts = np.column_stack([xs[s:e], ys[s:e]])
                            runs.append(np.rint(pts * 16).astype(np.int32).reshape(-1, 1, 2))
            if runs:
                cv2.polylines(canvas, runs, False, color, 1, cv2.LINE_AA, shift=4)
    log.info(f"  [overlay] Drew tracked grooves from {npz_path.name} (cyan=rise, orange=fall)")


def draw_labels(
    canvas: np.ndarray, labels: list[tuple[float, str]], y0: int, horizontal: bool
) -> None:
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    size = max(0.45, min(1.2, min(h, w) / 900.0))
    thick = max(1, round(size * 1.8))
    for y_abs, text in labels:
        pos = round(y_abs - y0)
        (tw, th), _ = cv2.getTextSize(text, font, size, thick)
        if horizontal:
            cv2.line(canvas, (pos, 0), (pos, 40), (255, 255, 255), 1)
            x, y = pos + 6, th + 6
        else:
            cv2.line(canvas, (w - 40, pos), (w - 1, pos), (255, 255, 255), 1)
            x, y = w - tw - 6, pos - 6
        org = (max(4, min(x, w - tw - 4)), max(th + 4, min(y, h - 4)))
        cv2.putText(canvas, text, org, font, size, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(canvas, text, org, font, size, (255, 255, 255), thick, cv2.LINE_AA)


# --- Disc rendering -----------------------------------------------------------

def _disc_maps(
    rev_rows: int, width: int, n_ang: int, n_rad: int,
    x0: float, scale: float, r_min: float, r_max: float, disc_size: int, pad_y: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    px_per_r = 0.48 * disc_size / r_max
    axis = np.arange(disc_size, dtype=np.float32) - 0.5 * (disc_size - 1)
    r = np.hypot(axis[None, :], axis[:, None]) / px_per_r
    turn = np.mod(np.arctan2(axis[:, None], axis[None, :]) / (2.0 * np.pi), 1.0)
    # Exact pixel-center alignment across scale & 0/360 degree wrap
    map_x = (((r - r_min) * scale - x0) * (n_rad / width) - 0.5).astype(np.float32)
    map_y = ((turn * rev_rows) * (n_ang / rev_rows) + (pad_y - 0.5)).astype(np.float32)
    return map_x, map_y, r, px_per_r


def render_disc_float(
    ring: np.ndarray,
    valid: np.ndarray,
    x0: float,
    scale: float,
    r_min: float,
    r_max: float,
    disc_size: int,
    bg: int = 12,
    look: str = "vinyl",
) -> np.ndarray:
    """
    Anti-aliased disc rendered in LINEAR float32 light before tone mapping:
      1. premultiplied INTER_AREA downsample -> prevents groove moire;
      2. INTER_CUBIC remap with 3 wrapped rows -> crisp seam-free concentric grooves;
      3. perceptual asinh tone map + smooth 1.5 px anti-aliased disc border.
    """
    rev_rows, width = ring.shape[:2]
    px_per_r = 0.48 * disc_size / r_max
    n_ang = max(2, min(rev_rows, int(np.ceil(2.0 * np.pi * r_max * px_per_r)), CV_MAX_DIM - 6))
    n_rad = max(2, min(width, int(np.ceil(width * px_per_r / scale)), CV_MAX_DIM))

    vf = valid.astype(np.float32)
    rf = np.where(valid, np.nan_to_num(ring, nan=0.0), 0.0).astype(np.float32)
    if (n_ang, n_rad) != (rev_rows, width):
        num = cv2.resize(rf * vf, (n_rad, n_ang), interpolation=cv2.INTER_AREA)
        den = cv2.resize(vf, (n_rad, n_ang), interpolation=cv2.INTER_AREA)
        ok = den > 1e-4
        rf = np.zeros_like(num)
        np.divide(num, den, out=rf, where=ok)
        vf = den

    pad_y = 3
    rf_pad = np.concatenate([rf[-pad_y:], rf, rf[:pad_y]], axis=0)
    vf_pad = np.concatenate([vf[-pad_y:], vf, vf[:pad_y]], axis=0)
    map_x, map_y, r, px_per_r = _disc_maps(
        rev_rows, width, n_ang, n_rad, x0, scale, r_min, r_max, disc_size, pad_y=pad_y
    )

    disc_f = cv2.remap(rf_pad, map_x, map_y, interpolation=cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REPLICATE)
    np.maximum(disc_f, 0.0, out=disc_f)
    alpha = cv2.remap(vf_pad, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    alpha *= np.clip((r - r_min) * px_per_r + 0.5, 0.0, 1.0)
    alpha *= np.clip((r_max - r) * px_per_r + 0.5, 0.0, 1.0)

    disc_valid = alpha > 0.05
    mapped = tone_map_to_u8(disc_f, disc_valid, look=look, bg=bg).astype(np.float32)
    out = alpha * mapped + (1.0 - alpha) * float(bg)
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def render_disc(
    ring: np.ndarray, x0: float, scale: float, r_min: float, r_max: float,
    disc_size: int, bg: int = 12, valid: np.ndarray | None = None,
) -> np.ndarray:
    """Map an 8-bit revolution ring onto a round disc image with anti-aliased border."""
    rev_rows, width = ring.shape[:2]
    px_per_r = 0.48 * disc_size / r_max
    n_ang = max(2, min(rev_rows, int(np.ceil(2.0 * np.pi * r_max * px_per_r)), CV_MAX_DIM - 6))
    n_rad = max(2, min(width, int(np.ceil(width * px_per_r / scale)), CV_MAX_DIM))
    if (n_ang, n_rad) != (rev_rows, width):
        ring = cv2.resize(ring, (n_rad, n_ang), interpolation=cv2.INTER_AREA)
    vf = valid.astype(np.float32) if valid is not None else np.ones((rev_rows, width), np.float32)
    if (n_ang, n_rad) != (rev_rows, width):
        vf = cv2.resize(vf, (n_rad, n_ang), interpolation=cv2.INTER_AREA)

    pad_y = 3
    ring_pad = np.concatenate([ring[-pad_y:], ring, ring[:pad_y]], axis=0)
    vf_pad = np.concatenate([vf[-pad_y:], vf, vf[:pad_y]], axis=0)
    map_x, map_y, r, px_per_r = _disc_maps(
        rev_rows, width, n_ang, n_rad, x0, scale, r_min, r_max, disc_size, pad_y=pad_y
    )

    disc = cv2.remap(ring_pad, map_x, map_y, interpolation=cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.remap(vf_pad, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    alpha *= np.clip((r - r_min) * px_per_r + 0.5, 0.0, 1.0)
    alpha *= np.clip((r_max - r) * px_per_r + 0.5, 0.0, 1.0)

    a_m = alpha[..., None] if disc.ndim == 3 else alpha
    out = a_m * disc.astype(np.float32) + (1.0 - a_m) * float(bg)
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


# --- Output -------------------------------------------------------------------

def save_image(path: Path, img: np.ndarray) -> None:
    path = Path(path)
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    suffix = path.suffix.lower()
    if suffix in (".jpg", ".jpeg") and max(h, w) > 65_500:
        path = path.with_suffix(".png")
        suffix = ".png"
        log.info(f"  JPEG cannot store {w}x{h} px; writing {path.name} instead.")
    path.parent.mkdir(parents=True, exist_ok=True)

    if suffix in TIFF_SUFFIXES or max(h, w) > 65_000 or h * w > 2**30:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img)
        pil_img.save(path, **({"compression": "tiff_adobe_deflate"} if suffix in TIFF_SUFFIXES else {}))
    elif not cv2.imwrite(str(path), img):
        raise RuntimeError(f"Failed to write image: {path}")
    log.info(f"Saved {path} ({w}x{h} px, {path.stat().st_size / 1e6:.1f} MB)")


# --- Public helpers (used by combine_layers.py) -------------------------------

def build_strip_float(
    layer: str,
    scale: float,
    mode: str = "feather",
    y_range: tuple[int, int] | None = None,
    use_tracking_shifts: bool = True,
    shade_fix: bool = True,
    exposure_match: bool = True,
    prefilter: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return normalized linear float32 strip, bool valid mask, and geometry info dict."""
    reg = load_registration(layer)
    if use_tracking_shifts:
        reg, _ = apply_tracking_shifts(layer, reg, close_loop_tx=True)
    m = accumulate_frames(
        reg, scale, mode, y_range, prefilter=prefilter,
        shade_fix=shade_fix, exposure_match=exposure_match,
    )
    if y_range is None:
        trim(m)
    acc = m.acc[0]
    valid = m.wsum[0] > MIN_WEIGHT
    np.divide(acc, m.wsum[0], out=acc, where=valid)
    acc[~valid] = 0.0
    info = {
        "x0": m.x0, "y0": m.y0, "scale": scale,
        "r_min": float(reg["r_min"]), "r_max": float(reg["r_max"]),
        "rev_len_px": _rev_len(reg), "tx_ref_s": m.tx_ref,
    }
    return acc, valid, info


def build_strip(
    layer: str, scale: float, mode: str, y_range: tuple[int, int] | None,
    overlay_tracks: bool, labels: bool, look: str = "vinyl",
    use_tracking_shifts: bool = True, shade_fix: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Backwards-compatible API returning (8-bit image, valid mask, info dict)."""
    reg = load_registration(layer)
    if use_tracking_shifts:
        reg, _ = apply_tracking_shifts(layer, reg, close_loop_tx=not overlay_tracks)
    m = accumulate_frames(reg, scale, mode, y_range, shade_fix=shade_fix)
    if y_range is None:
        trim(m)
    img, valid = render(m, look=look)
    if overlay_tracks:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        draw_tracks_overlay(img, layer, scale, m.x0, m.y0)
    if labels and mode == "check":
        draw_labels(img, m.labels, m.y0, horizontal=False)
    info = {
        "x0": m.x0, "y0": m.y0, "scale": scale,
        "r_min": float(reg["r_min"]), "r_max": float(reg["r_max"]),
        "rev_len_px": _rev_len(reg), "tx_ref_s": m.tx_ref,
    }
    return img, valid, info


def wrap_circular(
    strip: np.ndarray,
    valid: np.ndarray,
    info: dict,
    disc_size: int = 3600,
    bg: int = 12,
    look: str = "vinyl",
) -> np.ndarray:
    """Wrap a strip (float32 linear OR 8-bit) into an anti-aliased disc image."""
    rev = info.get("rev_len_px")
    if not rev:
        raise RuntimeError("No revolution length in info; cannot wrap to a disc.")
    scale = float(info["scale"])
    rev_f = float(rev) * scale
    rev_rows = max(1, int(round(rev_f)))
    h, w = strip.shape[:2]
    rows = np.flatnonzero(valid.any(axis=1))
    if rows.size == 0:
        raise RuntimeError("Strip has no valid pixels.")

    row_w = np.ones(h, dtype=np.float32)
    ra, rb = int(rows[0]), int(rows[-1]) + 1
    taper = min((rb - ra) // 2, max(1, int(0.02 * rev_rows)))
    if taper > 1:
        ramp = np.linspace(0.0, 1.0, taper + 2, dtype=np.float32)[1:-1]
        row_w[ra:ra + taper] = ramp
        row_w[rb - taper:rb] = ramp[::-1]

    color = strip.ndim == 3
    num = np.zeros((rev_rows, w, strip.shape[2]) if color else (rev_rows, w), np.float32)
    den = np.zeros((rev_rows, w), np.float32)
    y0 = int(info["y0"])
    for row, n, dst in fold_chunks(h, y0, rev_f, rev_rows):
        wgt = valid[row:row + n].astype(np.float32) * row_w[row:row + n, None]
        val = strip[row:row + n].astype(np.float32)
        val *= wgt[..., None] if color else wgt
        den[dst:dst + n] += wgt
        num[dst:dst + n] += val
    ok = den > MIN_WEIGHT
    np.divide(num, den, out=num, where=ok[..., None] if color else ok)
    x0_adj = int(info["x0"]) - float(info.get("tx_ref_s", 0.0))

    if np.issubdtype(strip.dtype, np.floating) and not color:
        return render_disc_float(num, ok, x0_adj, scale, float(info["r_min"]),
                                 float(info["r_max"]), disc_size, bg=bg, look=look)
    ring = to_u8(num, ok, 0.0, 255.0)
    return render_disc(ring, x0_adj, scale, float(info["r_min"]),
                       float(info["r_max"]), disc_size, bg=bg, valid=ok)


# --- CLI ----------------------------------------------------------------------

def default_name(args: argparse.Namespace) -> str:
    tracks = "_tracks" if args.overlay_tracks else ""
    if args.circular:
        mode = "" if args.mode == "feather" else f"_{args.mode}"
        return f"{args.layer}_disc{mode}{tracks}.png"
    rows = f"_{args.y_range[0]}-{args.y_range[1]}" if args.y_range else ""
    rotated = "_h" if args.horizontal else ""
    ext = ".tif" if args.scale >= 0.6 and not args.y_range else ".png"
    return f"{args.layer}_strip_{args.mode}_s{args.scale:g}{rows}{tracks}{rotated}{ext}"


def parse_y_range(text: str) -> tuple[int, int]:
    try:
        start, end = (int(v) for v in text.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError("expected START:END, e.g. 42000:56000") from None
    if end <= start:
        raise argparse.ArgumentTypeError("END must be greater than START")
    return start, end


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build one aligned panoramic vinyl image from cached frames.")
    p.add_argument("--project", type=Path, default=None, help="project.toml (default: ./project.toml if present)")
    p.add_argument("--layer", default=None)
    p.add_argument("--scale", type=float, default=0.25,
                   help="0.25 is viewer-friendly (~34k px tall); 1.0 = full res")
    p.add_argument("--mode", choices=["feather", "check"], default="feather",
                   help="feather = blended image; check = even/odd frames in green/magenta")
    p.add_argument("--look", choices=["vinyl", "linear"], default="vinyl",
                   help="vinyl = asinh black-vinyl tone map; linear = legacy p1..p99.5 stretch")
    p.add_argument("--y-range", type=parse_y_range, default=None, metavar="START:END",
                   help="Optional full-res row crop, e.g. 42000:56000")
    p.add_argument("--overlay-tracks", action="store_true",
                   help="Draw cyan/orange tracked grooves on top")
    p.add_argument("--no-labels", action="store_true", help="Hide frame labels in check mode")
    p.add_argument("--no-prefilter", action="store_true")
    p.add_argument("--no-shade-fix", action="store_true", help="Skip 2D lamp-angle shading equalization")
    p.add_argument("--no-exposure-match", action="store_true", help="Skip overlap scalar exposure match")
    p.add_argument("--no-tracking-shifts", action="store_true", help="Ignore tracking_report.json seam steps")
    p.add_argument("--circular", action="store_true",
                   help="Wrap strip back into a 360-degree round disc image")
    p.add_argument("--disc-size", type=int, default=4096, help="Disc image side in px")
    p.add_argument("--horizontal", action="store_true",
                   help="Rotate strip 90 deg to scroll left-to-right")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    if args.scale <= 0:
        p.error("--scale must be positive")
    if args.circular and (args.y_range or args.horizontal):
        p.error("--circular cannot be combined with --y-range or --horizontal")
    if not 64 <= args.disc_size <= CV_MAX_DIM:
        p.error(f"--disc-size must be between 64 and {CV_MAX_DIM}")
    if (args.out and args.out.suffix.lower() not in TIFF_SUFFIXES
            and hasattr(cv2, "haveImageWriter") and not cv2.haveImageWriter(str(args.out))):
        p.error(f"--out has an unsupported image extension: {args.out.name}")
    return args


def main() -> None:
    from vinyl2audio.settings import default_project_path, load_project

    args = parse_args()
    proj_path = default_project_path(args.project)
    project = load_project(proj_path) if proj_path else None
    if project is not None:
        config.RAW_DIR, config.CACHE_DIR, config.DEBUG_DIR, config.OUT_DIR = (
            project.raw_dir, project.cache_dir, project.debug_dir, project.out_dir)
    if args.layer is None:
        args.layer = project.layer_names[0] if project else "outer"
    elif project is not None and args.layer not in project.layer_names:
        raise SystemExit(f"--layer must be one of {list(project.layer_names)}, got {args.layer!r}")
    reg = load_registration(args.layer)
    if not args.no_tracking_shifts:
        reg, _ = apply_tracking_shifts(args.layer, reg, close_loop_tx=not args.overlay_tracks)
    rev_f = revolution_length(reg) * args.scale if args.circular else 0.0

    m = accumulate_frames(
        reg, args.scale, args.mode, args.y_range,
        prefilter=not args.no_prefilter,
        shade_fix=not args.no_shade_fix,
        exposure_match=not args.no_exposure_match,
    )
    if args.circular:
        fold_revolution(m, rev_f)
    elif args.y_range is None:
        trim(m)

    if args.circular and args.mode == "feather" and not args.overlay_tracks:
        ring = m.acc[0]
        valid = m.wsum[0] > MIN_WEIGHT
        np.divide(ring, m.wsum[0], out=ring, where=valid)
        ring[~valid] = 0.0
        img = render_disc_float(ring, valid, m.x0 - m.tx_ref, args.scale,
                                float(reg["r_min"]), float(reg["r_max"]),
                                args.disc_size, bg=12, look=args.look)
    else:
        img, valid = render(m, look=args.look)
        if args.overlay_tracks:
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            draw_tracks_overlay(img, args.layer, args.scale, m.x0, m.y0,
                                wrap_period=rev_f if args.circular else None)
        if args.circular:
            img = render_disc(img, m.x0 - m.tx_ref, args.scale,
                              float(reg["r_min"]), float(reg["r_max"]),
                              args.disc_size, bg=12, valid=valid)
        else:
            if args.horizontal:
                img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            if args.mode == "check" and not args.no_labels:
                draw_labels(img, m.labels, m.y0, args.horizontal)

    save_image(args.out or (config.OUT_DIR / default_name(args)), img)


# --- Disc combination (formerly combine_layers.py) --------------------------------------

LAYERS = ("outer", "middle")


def to_revolution(
    strip: np.ndarray,
    valid: np.ndarray,
    info: dict,
    n_theta: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold a registered float32 strip onto one revolution (rows = 360 degrees)."""
    if n_theta < 2:
        raise ValueError("n_theta must be at least 2")

    h, width = strip.shape
    rev_f = float(info["rev_len_px"]) * float(info["scale"])
    rev = int(round(rev_f))
    if rev < 2:
        raise ValueError(f"Invalid revolution length: {rev}")

    rows = np.flatnonzero(valid.any(axis=1))
    if rows.size == 0:
        raise ValueError("Layer contains no valid pixels")

    first, last = int(rows[0]), int(rows[-1]) + 1
    taper = max(1, min((last - first) // 2, int(0.02 * rev)))
    row_weight = np.ones(h, np.float32)
    if taper > 1:
        ramp = np.linspace(0.0, 1.0, taper + 2, dtype=np.float32)[1:-1]
        row_weight[first:first + taper] = ramp
        row_weight[last - taper:last] = ramp[::-1]

    numerator = np.zeros((rev, width), np.float32)
    denominator = np.zeros((rev, width), np.float32)

    y0 = int(info["y0"])
    for row, n, dst in fold_chunks(h, y0, rev_f, rev):
        weights = valid[row:row + n].astype(np.float32) * row_weight[row:row + n, None]
        numerator[dst:dst + n] += strip[row:row + n].astype(np.float32) * weights
        denominator[dst:dst + n] += weights

    numerator = cv2.resize(numerator, (width, n_theta), interpolation=cv2.INTER_LINEAR)
    denominator = cv2.resize(denominator, (width, n_theta), interpolation=cv2.INTER_LINEAR)
    good = denominator > 1e-6
    values = np.zeros_like(numerator)
    np.divide(numerator, denominator, out=values, where=good)
    return values, good


def place(
    values: np.ndarray,
    valid: np.ndarray,
    x: float,
    n_r: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Place a layer on the shared radius grid using sub-pixel interpolation."""
    n_theta, width = values.shape
    numerator = np.zeros((n_theta, n_r), np.float32)
    denominator = np.zeros((n_theta, n_r), np.float32)

    left = int(np.floor(x))
    fraction = float(x - left)

    for col, weight in ((left, 1.0 - fraction), (left + 1, fraction)):
        if weight <= 1e-8:
            continue
        dst_lo = max(0, col)
        dst_hi = min(n_r, col + width)
        if dst_hi <= dst_lo:
            continue

        src_lo = dst_lo - col
        src_hi = dst_hi - col
        mask = valid[:, src_lo:src_hi]
        w = mask.astype(np.float32) * weight
        numerator[:, dst_lo:dst_hi] += values[:, src_lo:src_hi] * w
        denominator[:, dst_lo:dst_hi] += w

    good = denominator > 1e-6
    result = np.zeros_like(numerator)
    np.divide(numerator, denominator, out=result, where=good)
    return result, good


def _polar_y_hp(img: np.ndarray, valid: np.ndarray, blur_y: int) -> np.ndarray:
    """Wrap-aware vertical high-pass feature (cancels straight grooves & lighting DC)."""
    by = max(5, blur_y | 1)
    pad = min(by, img.shape[0] - 1)
    v = np.where(valid, img, 0.0).astype(np.float32)
    w = valid.astype(np.float32)
    vp = np.pad(v, ((pad, pad), (0, 0)), mode="wrap")
    wp = np.pad(w, ((pad, pad), (0, 0)), mode="wrap")
    sy = by * 0.25
    num = cv2.GaussianBlur(vp, (1, by), 0, sy)[pad:-pad]
    den = cv2.GaussianBlur(wp, (1, by), 0, sy)[pad:-pad]
    bg = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 0.0)
    feat = np.where(valid, img - bg, 0.0).astype(np.float32)
    if np.any(valid):
        vals = feat[valid]
        med = float(np.median(vals))
        std = float(np.std(vals)) + 1e-6
        feat = np.where(valid, np.clip((feat - med) / std, -4.0, 4.0), 0.0).astype(np.float32)
    return feat


def find_offset(
    a: np.ndarray,
    va: np.ndarray,
    b: np.ndarray,
    vb: np.ndarray,
    max_d: int,
    scale: float,
    min_cycles: int = 30,
    min_cols: int = 24,
) -> tuple[int, float, float, float] | None:
    """Find angular and radial shifts of b that best match a using Y-modulation features."""
    n = a.shape[0]
    if b.shape[0] != n:
        raise ValueError("Layers must have the same angular resolution")

    cov_a = va.mean(axis=0) > 0.5
    cov_b = vb.mean(axis=0) > 0.5
    ia, ib = np.flatnonzero(cov_a), np.flatnonzero(cov_b)
    if not ia.size or not ib.size:
        return None

    lo = max(0, max(int(ia[0]), int(ib[0])) - max_d)
    hi = min(a.shape[1], min(int(ia[-1]), int(ib[-1])) + 1 + max_d)
    k = hi - lo
    if k < min_cols:
        return None

    blur_y = max(9, int(round(25.0 * scale)) | 1)
    fa_roi = _polar_y_hp(a[:, lo:hi], va[:, lo:hi], blur_y=blur_y)
    fb_roi = _polar_y_hp(b[:, lo:hi], vb[:, lo:hi], blur_y=blur_y)
    cov_a_roi = cov_a[lo:hi]
    cov_b_roi = cov_b[lo:hi]

    def spectrum(feat: np.ndarray, coverage: np.ndarray) -> np.ndarray:
        freq = np.fft.rfft(feat, axis=0).astype(np.complex64)
        freq[: min(min_cycles, freq.shape[0])] = 0
        freq[:, ~coverage] = 0
        return freq

    fa = spectrum(fa_roi, cov_a_roi)
    fb = spectrum(fb_roi, cov_b_roi)

    size = cv2.getOptimalDFTSize(k + max_d)
    cross = np.fft.fft(fa, size, axis=1) * np.conj(np.fft.fft(fb, size, axis=1))
    lags = np.arange(-max_d, max_d + 1)
    radial_corr = np.fft.ifft(cross, axis=1)[:, lags % size]
    corr = np.fft.irfft(radial_corr, n=n, axis=0)

    energy_a = (np.abs(fa) ** 2).sum(axis=0) * 2.0 / n
    energy_b = (np.abs(fb) ** 2).sum(axis=0) * 2.0 / n

    for j, d in enumerate(lags):
        cols = np.arange(max(d, 0), k + min(d, 0))
        cols = cols[cov_a_roi[cols] & cov_b_roi[cols - d]]
        if cols.size < min_cols:
            corr[:, j] = -1.0
        else:
            norm = np.sqrt(energy_a[cols].sum() * energy_b[cols - d].sum())
            corr[:, j] /= norm + 1e-12

    shift, lag_index = np.unravel_index(np.argmax(corr), corr.shape)
    peak = float(corr[shift, lag_index])
    if not np.isfinite(peak) or peak <= 0:
        return None

    angular_distance = np.abs((np.arange(n) - shift + n // 2) % n - n // 2)
    far = angular_distance > max(1, n // 180)
    second_peak = float(corr[far, :].max()) if far.any() else 0.0
    uniqueness = peak / max(second_peak, 1e-9)
    return int(shift), float(lags[lag_index]), peak, float(uniqueness)


def _overlap_ncc(fa: np.ndarray, fb: np.ndarray, m: np.ndarray) -> float:
    if int(m.sum()) < 200:
        return -1.0
    a, b = fa[m], fb[m]
    denom = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    return float(np.dot(a, b) / denom) if denom > 1e-12 else -1.0


def refine_and_warp_middle(
    outer: np.ndarray,
    v_outer: np.ndarray,
    middle: np.ndarray,
    v_middle: np.ndarray,
    scale: float,
    n_sectors: int = 16,
    fit: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit smooth 1st-harmonic radial/angular warp between outer and middle across
    16 sectors to remove relative spindle eccentricity & phase wobble around 360 deg.
    Only applied if post-warp overlap NCC improves.
    """
    n_theta, n_r = outer.shape
    ov_cols = np.flatnonzero((v_outer & v_middle).mean(axis=0) > 0.5)
    if ov_cols.size < max(32, int(round(80 * scale))):
        log.info("  [warp] Overlap too narrow for sector refinement; keeping global shift.")
        return middle, v_middle

    c0, c1 = int(ov_cols[0]), int(ov_cols[-1]) + 1
    ov_w = c1 - c0
    pad_x = min(max(4, int(round(20 * scale))), max(4, ov_w // 4))
    pad_y = max(6, int(round(32 * scale)))
    if ov_w - 2 * pad_x < 12:
        return middle, v_middle

    blur_y = max(9, int(round(25.0 * scale)) | 1)
    f_out = _polar_y_hp(outer[:, c0:c1], v_outer[:, c0:c1], blur_y=blur_y)
    f_mid = _polar_y_hp(middle[:, c0:c1], v_middle[:, c0:c1], blur_y=blur_y)
    ncc_before = _overlap_ncc(f_out, f_mid, v_outer[:, c0:c1] & v_middle[:, c0:c1])

    sec_h = max(64, int(round(n_theta / n_sectors)))
    thetas, dxs, dys, nccs = [], [], [], []
    for s in range(n_sectors):
        y_center = int(round((s + 0.5) * n_theta / n_sectors))
        y0 = y_center - sec_h // 2
        idx_src = np.arange(y0 - pad_y, y0 + sec_h + pad_y) % n_theta
        idx_tpl = np.arange(y0, y0 + sec_h) % n_theta
        if v_mid_ok := float(v_middle[idx_tpl, c0 + pad_x : c1 - pad_x].mean()) < 0.75:
            continue
        if float(v_outer[idx_src, c0:c1].mean()) < 0.75:
            continue
        tpl = f_mid[idx_tpl, pad_x : ov_w - pad_x]
        if float(np.std(tpl)) < 1e-4:
            continue
        src = f_out[idx_src]
        res = cv2.matchTemplate(src, tpl, cv2.TM_CCOEFF_NORMED)
        _, mv, _, (mx, my) = cv2.minMaxLoc(res)
        if mv < 0.20:
            continue
        sx, sy = subpixel_2d(res, mx, my)
        dx_s = (mx + sx) - pad_x
        dy_s = (my + sy) - pad_y
        thetas.append(2.0 * np.pi * (y_center / n_theta))
        dxs.append(dx_s)
        dys.append(dy_s)
        nccs.append(float(mv))

    if len(thetas) < 6:
        log.info(f"  [warp] Only {len(thetas)}/{n_sectors} sectors matched; keeping global shift.")
        return middle, v_middle

    th = np.array(thetas, dtype=np.float64)
    A = np.column_stack([np.ones_like(th), np.cos(th), np.sin(th)])
    qx = least_squares(lambda p: A @ p - np.array(dxs), [0.0, 0.0, 0.0], loss="soft_l1", f_scale=1.0).x
    qy = least_squares(lambda p: A @ p - np.array(dys), [0.0, 0.0, 0.0], loss="soft_l1", f_scale=1.5).x

    th_all = 2.0 * np.pi * (np.arange(n_theta, dtype=np.float64) / n_theta)
    dx_fit = qx[0] + qx[1] * np.cos(th_all) + qx[2] * np.sin(th_all)
    dy_fit = qy[0] + qy[1] * np.cos(th_all) + qy[2] * np.sin(th_all)

    max_shift = 60.0 * scale
    if float(np.max(np.abs(dx_fit))) > max_shift or float(np.max(np.abs(dy_fit))) > max_shift:
        log.info("  [warp] Fitted warp exceeded +/-60 full-res px; keeping global shift.")
        return middle, v_middle

    pad_wrap = max(4, int(np.ceil(float(np.max(np.abs(dy_fit))))) + 4)
    mid_pad = np.pad(middle, ((pad_wrap, pad_wrap), (0, 0)), mode="wrap")
    vm_pad = np.pad(v_middle.astype(np.float32), ((pad_wrap, pad_wrap), (0, 0)), mode="wrap")

    xs = np.arange(n_r, dtype=np.float32)[None, :] - dx_fit.astype(np.float32)[:, None]
    ys = ((np.arange(n_theta, dtype=np.float64) - dy_fit) % n_theta + pad_wrap).astype(np.float32)[:, None]
    map_x = np.ascontiguousarray(xs)
    map_y = np.ascontiguousarray(np.broadcast_to(ys, (n_theta, n_r)))

    mid_w = cv2.remap(mid_pad, map_x, map_y, interpolation=cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    np.maximum(mid_w, 0.0, out=mid_w)
    vm_w = cv2.remap(vm_pad, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.5

    f_mid_after = _polar_y_hp(mid_w[:, c0:c1], vm_w[:, c0:c1], blur_y=blur_y)
    ncc_after = _overlap_ncc(f_out, f_mid_after, v_outer[:, c0:c1] & vm_w[:, c0:c1])
    rx_amp = float(np.hypot(qx[1], qx[2])) / scale
    ry_amp = float(np.hypot(qy[1], qy[2])) / scale
    log.info(
        f"  [warp] {len(thetas)}/{n_sectors} sectors (med ncc={np.median(nccs):.3f}) | "
        f"rel ecc dr={rx_amp:.1f} px, dtheta={ry_amp:.1f} px | overlap NCC {ncc_before:.3f} -> {ncc_after:.3f}"
    )
    if ncc_after < ncc_before:
        log.info("  [warp] NCC did not improve; keeping global shift.")
        return middle, v_middle
    if fit is not None:  # full-resolution px and turns, for the needle in the report
        fit["dr"] = (qx / scale).tolist()
        fit["turn"] = (qy / n_theta).tolist()
    return mid_w, vm_w


def edge_distance(valid: np.ndarray) -> np.ndarray:
    padded = np.pad(valid.astype(np.uint8), ((0, 0), (1, 1)))
    return cv2.distanceTransform(padded, cv2.DIST_L2, 3)[:, 1:-1]


def robust_match_brightness_float(
    outer: np.ndarray,
    middle: np.ndarray,
    overlap: np.ndarray,
) -> np.ndarray:
    """Match middle contrast and brightness to outer in linear float32 space."""
    if int(overlap.sum()) < 1000:
        log.info("WARNING: insufficient overlap for brightness matching")
        return middle

    a = outer[overlap]
    b = middle[overlap]
    aq = np.percentile(a, [10, 50, 90])
    bq = np.percentile(b, [10, 50, 90])
    gain = float((aq[2] - aq[0]) / max(bq[2] - bq[0], 1e-6))
    gain = float(np.clip(gain, 0.65, 1.50))
    offset = float(aq[1] - gain * bq[1])
    log.info(f"Brightness match (linear): gain={gain:.3f}, offset={offset:+.4f}")
    return np.maximum(middle * gain + offset, 0.0).astype(np.float32)


def _blur_wrap_norm(img: np.ndarray, valid: np.ndarray, sigma_r: float, sigma_t: float) -> np.ndarray:
    w = valid.astype(np.float32)
    v = np.where(valid, img, 0.0).astype(np.float32)
    pad = min(img.shape[0] - 1, max(4, int(np.ceil(3.0 * sigma_t))))
    vp = np.pad(v, ((pad, pad), (0, 0)), mode="wrap")
    wp = np.pad(w, ((pad, pad), (0, 0)), mode="wrap")
    num = cv2.GaussianBlur(vp, (0, 0), sigmaX=sigma_r, sigmaY=sigma_t)[pad:-pad]
    den = cv2.GaussianBlur(wp, (0, 0), sigmaX=sigma_r, sigmaY=sigma_t)[pad:-pad]
    return np.where(den > 1e-5, num / np.maximum(den, 1e-5), 0.0).astype(np.float32)


def merge_layers_float(
    outer: np.ndarray,
    v_outer: np.ndarray,
    middle: np.ndarray,
    v_middle: np.ndarray,
    blend_width: float,
    two_band: bool = True,
    scale: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend only genuine overlap; preserve all uncovered radial gaps."""
    valid = v_outer | v_middle
    overlap = v_outer & v_middle

    result = np.zeros(outer.shape, np.float32)
    only_outer = v_outer & ~v_middle
    only_middle = v_middle & ~v_outer
    result[only_outer] = outer[only_outer]
    result[only_middle] = middle[only_middle]

    if overlap.any():
        dist_o = edge_distance(v_outer)
        dist_m = edge_distance(v_middle)
        width = max(1.0, float(blend_width))
        t_hi = np.clip(0.5 + (dist_o - dist_m) / width, 0.0, 1.0)
        w_hi = (0.5 - 0.5 * np.cos(np.pi * t_hi)).astype(np.float32)

        if two_band:
            sigma = max(4.0, 120.0 * scale)
            low_o = _blur_wrap_norm(outer, v_outer, sigma_r=sigma, sigma_t=sigma)
            hi_o = np.where(v_outer, outer - low_o, 0.0).astype(np.float32)
            low_m = _blur_wrap_norm(middle, v_middle, sigma_r=sigma, sigma_t=sigma)
            hi_m = np.where(v_middle, middle - low_m, 0.0).astype(np.float32)

            t_lo = np.clip(dist_o / np.maximum(dist_o + dist_m, 1e-6), 0.0, 1.0)
            w_lo = (0.5 - 0.5 * np.cos(np.pi * t_lo)).astype(np.float32)
            blended = (w_lo * low_o + (1.0 - w_lo) * low_m) + (w_hi * hi_o + (1.0 - w_hi) * hi_m)
            del low_o, low_m, hi_o, hi_m
        else:
            blended = w_hi * outer + (1.0 - w_hi) * middle

        result[overlap] = np.maximum(blended[overlap], 0.0)

    return result, valid


def combine_main() -> None:
    from vinyl2audio.settings import default_project_path, load_project

    parser = argparse.ArgumentParser(
        description="Merge registered outer and middle vinyl layers into one disc image."
    )
    parser.add_argument("--project", type=Path, default=None, help="project.toml (default: ./project.toml if present)")
    parser.add_argument("--layers", nargs=2, default=None, metavar=("OUTER", "INNER"))
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--angle", type=float, help="Rotate middle clockwise in degrees; skips auto-alignment")
    parser.add_argument("--dr", type=float, default=0.0, help="Initial middle radial shift, full-resolution pixels")
    parser.add_argument("--search-dr", type=float, default=400.0, help="Radial alignment search range, full-resolution pixels")
    parser.add_argument("--blend", type=float, default=80.0, help="High-frequency overlap cross-fade width, full-resolution pixels")
    parser.add_argument("--disc-size", type=int, default=4096)
    parser.add_argument("--look", choices=["vinyl", "linear"], default="vinyl")
    parser.add_argument("--no-warp", action="store_true", help="Disable 16-sector eccentricity/phase refinement")
    parser.add_argument("--no-2band", action="store_true", help="Use single-band blend instead of 2-band Laplacian")
    parser.add_argument("--no-shade-fix", action="store_true")
    parser.add_argument("--no-tracking-shifts", action="store_true")
    parser.add_argument("--allow-gap", action="store_true",
                        help="Place layers at true physical radii with a dark gap when no overlap exists")
    parser.add_argument("--check", action="store_true", help="Show outer=green and middle=magenta for alignment inspection")
    args = parser.parse_args()

    if args.scale <= 0:
        parser.error("--scale must be positive")
    if args.search_dr < 0 or args.blend < 0:
        parser.error("--search-dr and --blend cannot be negative")
    if args.disc_size < 64 or args.disc_size > 32766:
        parser.error("--disc-size must be between 64 and 32766")

    scale = args.scale
    proj_path = default_project_path(args.project)
    project = load_project(proj_path) if proj_path else None
    if project is not None:
        config.RAW_DIR, config.CACHE_DIR, config.DEBUG_DIR, config.OUT_DIR = (
            project.raw_dir, project.cache_dir, project.debug_dir, project.out_dir)
    if args.layers is not None:
        layer_pair = tuple(args.layers)
    elif project is not None and len(project.layer_names) >= 2:
        layer_pair = tuple(project.layer_names[:2])
    else:
        layer_pair = LAYERS
    layers = [
        build_strip_float(
            name, scale, "feather", None,
            use_tracking_shifts=not args.no_tracking_shifts,
            shade_fix=not args.no_shade_fix,
        )
        for name in layer_pair
    ]
    infos = [info for _, _, info in layers]
    if not all(info.get("rev_len_px") for info in infos):
        raise SystemExit("Both registration_global.json files must contain a revolution length.")

    n_theta = int(round(max(float(info["rev_len_px"]) for info in infos) * scale))
    if n_theta < 2:
        raise SystemExit("Invalid angular resolution")

    left = [
        float(info["r_min"]) + (float(info["x0"]) - float(info["tx_ref_s"])) / scale
        for info in infos
    ]
    left[1] += args.dr

    for name, radius, (strip, _, _) in zip(layer_pair, left, layers):
        log.info(f"{name}: radius {radius:.1f} to {radius + strip.shape[1] / scale:.1f} full-res px")

    radial_search = args.search_dr
    r_lo = min(left) - radial_search
    r_hi = max(radius + strip.shape[1] / scale for radius, (strip, _, _) in zip(left, layers)) + radial_search
    n_r = int(np.ceil((r_hi - r_lo) * scale)) + 1
    x_outer, x_middle = [(radius - r_lo) * scale for radius in left]

    revolutions = [to_revolution(*layer, n_theta) for layer in layers]
    del layers

    outer, v_outer = place(*revolutions[0], x_outer, n_r)
    middle_initial, v_middle_initial = place(*revolutions[1], x_middle, n_r)

    if args.angle is None:
        found = find_offset(
            outer, v_outer, middle_initial, v_middle_initial,
            max(1, round(args.search_dr * scale)), scale=scale,
        )
        if found is None:
            o_cols = np.flatnonzero(v_outer.any(axis=0))
            m_cols = np.flatnonzero(v_middle_initial.any(axis=0))
            gap_px = (int(o_cols[0]) - int(m_cols[-1]) - 1) / scale if (o_cols.size and m_cols.size) else float("nan")
            if not args.allow_gap:
                raise SystemExit(
                    f"Could not match the layers (radial gap ≈ {gap_px:.1f} full-res px, "
                    f"{gap_px * 3.92e-3:.2f} mm). Try --search-dr 900, supply --angle and --dr, "
                    "or pass --allow-gap to render true physical spacing."
                )
            log.info(
                f"  [gap] No overlap found (gap ≈ {gap_px:.1f} px / {gap_px * 3.92e-3:.2f} mm); "
                "placing at physical radii. Middle rotation relative to outer is unknown "
                "(0° default); pass --angle to align a known angular feature."
            )
            shift, radial_shift = 0, 0.0
        else:
            shift, radial_shift, score, uniqueness = found
            angle = (shift / n_theta * 360.0 + 180.0) % 360.0 - 180.0
            log.info("\n=== ALIGNMENT DIAGNOSTICS ===")
            log.info(f"Angular correction: {angle:.4f} degrees")
            log.info(f"Radial correction:  {radial_shift / scale:.2f} full-res pixels")
            log.info(f"Correlation score:  {score:.5f}")
            log.info(f"Peak uniqueness:    {uniqueness:.3f}")
            log.info("============================\n")
            if uniqueness < 1.5:
                log.info("WARNING: Ambiguous angular alignment; inspect the --check output.")
            if score < 0.05:
                log.info("WARNING: Weak correlation; do not assume the alignment is correct.")
    else:
        shift = int(round(args.angle / 360.0 * n_theta))
        radial_shift = 0.0
        log.info(f"Using manual angular correction: {args.angle:.4f} degrees")

    middle, v_middle = place(
        np.roll(revolutions[1][0], shift, axis=0),
        np.roll(revolutions[1][1], shift, axis=0),
        x_middle + radial_shift,
        n_r,
    )
    del revolutions

    warp: dict = {}
    if not args.no_warp:
        middle, v_middle = refine_and_warp_middle(outer, v_outer, middle, v_middle, scale=scale, fit=warp)

    overlap = v_outer & v_middle
    if not args.check:
        middle = robust_match_brightness_float(outer, middle, overlap)
        middle[~v_middle] = 0.0

    valid = v_outer | v_middle
    cols = np.flatnonzero(valid.any(axis=0))
    if cols.size == 0:
        raise SystemExit("The merged image contains no valid pixels")
    c0, c1 = int(cols[0]), int(cols[-1]) + 1

    r_min = r_lo + c0 / scale
    r_max = r_lo + c1 / scale
    tag = "check" if args.check else "blend"
    strip_path = config.OUT_DIR / f"combined_strip_{tag}_s{scale:g}.png"
    disc_path = config.OUT_DIR / f"combined_disc_{tag}.png"

    if args.check:
        o_c, vo_c = outer[:, c0:c1], v_outer[:, c0:c1]
        m_c, vm_c = middle[:, c0:c1], v_middle[:, c0:c1]
        if args.look == "linear":
            lo, hi = stretch_limits([(o_c, vo_c), (m_c, vm_c)])
            o_u8 = to_u8(o_c, vo_c, lo, hi)
            m_u8 = to_u8(m_c, vm_c, lo, hi)
        else:
            lo, knee, inv_norm = vinyl_tone_params([(o_c, vo_c), (m_c, vm_c)])
            o_u8 = to_u8_vinyl(o_c, vo_c, lo, knee, inv_norm)
            m_u8 = to_u8_vinyl(m_c, vm_c, lo, knee, inv_norm)
        image_u8 = cv2.merge([m_u8, o_u8, m_u8])
        val_c = vo_c | vm_c
        save_image(strip_path, image_u8)
        save_image(disc_path, render_disc(image_u8, 0.0, scale, r_min, r_max, args.disc_size, bg=12, valid=val_c))
    else:
        merged, val_merged = merge_layers_float(
            outer, v_outer, middle, v_middle,
            blend_width=args.blend * scale,
            two_band=not args.no_2band,
            scale=scale,
        )
        merged = merged[:, c0:c1]
        val_merged = val_merged[:, c0:c1]
        if args.look == "linear":
            lo, hi = stretch_limits([(merged, val_merged)])
            strip_u8 = to_u8(merged, val_merged, lo, hi)
        else:
            lo, knee, inv_norm = vinyl_tone_params([(merged, val_merged)])
            strip_u8 = to_u8_vinyl(merged, val_merged, lo, knee, inv_norm)
        save_image(strip_path, strip_u8)
        save_image(
            disc_path,
            render_disc_float(merged, val_merged, 0.0, scale, r_min, r_max,
                              args.disc_size, bg=12, look=args.look),
        )
        # how each layer was placed, so the report can put a needle on this picture
        save_json(disc_path.with_suffix(".json"), {
            "disc_size": args.disc_size,
            "r_max": r_max,
            "layers": {
                layer_pair[0]: {"turn_shift": 0.0, "radial_shift": 0.0, "warp": None},
                layer_pair[1]: {"turn_shift": shift / n_theta,
                                "radial_shift": args.dr + radial_shift / scale,
                                "warp": warp or None},
            },
        })


if __name__ == "__main__":
    # `python -m vinyl2audio.viz.disc [combine] ...`
    import logging
    import sys

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if sys.argv[1:2] == ["combine"]:
        del sys.argv[1]
        combine_main()
    else:
        main()
