"""Frame geometry: groove-angle estimation, rotation, and polar unwrapping."""
from __future__ import annotations

import cv2
import numpy as np


def estimate_groove_angle_deg(img: np.ndarray) -> float:
    """
    Closed-form structure-tensor orientation (handles ANY angle in [-90, 90] deg).
    Returns the OpenCV CCW rotation angle (deg) that makes grooves run vertically.
    """
    scale = min(1.0, 1200.0 / max(img.shape))
    small = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 1.2)
    gx = cv2.Sobel(small, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_64F, 0, 1, ksize=3)
    # Double-angle tensor averages opposite gradient polarities cleanly
    jxx_minus_jyy = float(np.sum(gx * gx - gy * gy))
    jxy2 = float(np.sum(2.0 * gx * gy))
    # phi = atan2(gy, gx) dominant normal angle; rotating by +phi in OpenCV aligns normal to +X
    phi_rad = 0.5 * np.arctan2(jxy2, jxx_minus_jyy)
    return float(np.degrees(phi_rad))


def rotate_full(
    img: np.ndarray,
    angle_deg: float,
    interpolation: int = cv2.INTER_CUBIC,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rotate image CCW around center on an expanded canvas (zero corner clipping).
    Returns (rotated_image_with_replicated_border, eroded_valid_mask_uint8).
    """
    h, w = img.shape[:2]
    rad = np.radians(angle_deg)
    c, s = abs(np.cos(rad)), abs(np.sin(rad))
    new_w = int(np.ceil(w * c + h * s))
    new_h = int(np.ceil(w * s + h * c))

    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle_deg), 1.0)
    M[0, 2] += (new_w - w) / 2.0
    M[1, 2] += (new_h - h) / 2.0

    # Replicate border pixels so Sobel doesn't explode at padded rectangle edges
    rot = cv2.warpAffine(
        img, M, (new_w, new_h), flags=interpolation, borderMode=cv2.BORDER_REPLICATE
    )
    ones = np.full((h, w), 255, dtype=np.uint8)
    mask = cv2.warpAffine(
        ones, M, (new_w, new_h), flags=cv2.INTER_NEAREST, borderValue=0
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    mask = cv2.erode(mask, kernel)
    return rot, mask


def polar_unwrap_raw90(
    img_raw: np.ndarray,
    cx: float,
    cy: float,
    r_min: float,
    r_max: float,
    r_ref: float,
    scale: float = 1.0,
    interpolation: int = cv2.INTER_CUBIC,
    g1: float = 0.0,
    g2: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rotate raw frame by exact +90 deg CCW (zero interpolation) and polar-unwrap
    circular groove arcs around (cx, cy) into straight vertical lines:
      col -> radius r in [r_min, r_max]
      row -> arc length s = r_ref * (theta - th0)
    Returns (unwrapped_image, eroded_valid_mask_uint8).
    """
    rot = np.rot90(img_raw, k=1)
    h, w = rot.shape
    mask = np.full((h, w), 255, dtype=np.uint8)

    th_mid = np.arctan2(h * 0.5 - cy, r_ref)
    th_half = np.arctan2(h * 0.52, r_ref)
    th0, th1 = th_mid - th_half, th_mid + th_half

    dth = 1.0 / (r_ref * scale)
    dr = 1.0 / scale
    n_s = int(np.ceil((th1 - th0) / dth))
    n_r = int(np.ceil((r_max - r_min) / dr))

    rs = r_min + np.arange(n_r, dtype=np.float64) * dr
    ts = th0 + np.arange(n_s, dtype=np.float64) * dth
    u = cx + np.cos(ts)[:, None] * rs[None, :]
    v = cy + np.sin(ts)[:, None] * rs[None, :]
    if g1 != 0.0 or g2 != 0.0:
        # Closed-form inverse of u_f = u_d / (1 + g1*du_d + g2*dv_d): flat -> tilted sensor
        # Algebraically equivalent to scaling by r_norm without redundant divide/multiply temporaries.
        u0, v0 = w * 0.5, h * 0.5
        inv_rn = 1.0 / np.hypot(u0, v0)
        g1n, g2n = g1 * inv_rn, g2 * inv_rn
        du = u - u0
        dv = v - v0
        denom = 1.0 - g1n * du - g2n * dv
        inv_d = 1.0 / denom
        map_x = (u0 + du * inv_d).astype(np.float32)
        map_y = (v0 + dv * inv_d).astype(np.float32)
    else:
        map_x = u.astype(np.float32)
        map_y = v.astype(np.float32)

    unw = cv2.remap(
        rot,
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=cv2.BORDER_REPLICATE,
    )
    unw_m = cv2.remap(
        mask,
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    k = max(3, int(round(13 * scale)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    unw_m = cv2.erode(unw_m, kernel)
    return unw, unw_m


def estimate_pitch_px(img: np.ndarray, mask: np.ndarray) -> float:
    """Estimate median horizontal groove pitch (px) via autocorrelation of column profile."""
    h, w = img.shape
    y0, y1 = h // 3, 2 * h // 3
    strip = img[y0:y1]
    m_strip = mask[y0:y1] > 127
    col_valid = m_strip.mean(axis=0) > 0.8
    if col_valid.sum() < 200:
        return 100.0
    x_idx = np.where(col_valid)[0]
    prof = strip[:, x_idx[0] : x_idx[-1] + 1].mean(axis=0)
    # Use middle 60% to avoid border/rim artifacts skewing autocorrelation
    n_p = len(prof)
    prof = prof[int(n_p * 0.2) : int(n_p * 0.8)]
    prof = prof - np.median(prof)
    # Keep groove-scale variation (OpenCV ksize is (width, height))
    prof = prof - cv2.GaussianBlur(prof.reshape(1, -1).astype(np.float32), (151, 1), 50).ravel()
    ac = np.correlate(prof, prof, mode="full")[len(prof) - 1 :]
    ac = ac / (ac[0] + 1e-12)
    # Search realistic groove pitch range (15 px to 450 px)
    lo, hi = 15, min(450, len(ac) // 3)
    if hi <= lo + 5:
        return 100.0
    segment = ac[lo:hi]
    from scipy import signal
    peaks, props = signal.find_peaks(segment, prominence=0.10, distance=10)
    if len(peaks) > 0:
        # Pick the first strong peak (fundamental pitch, not a 2x/3x harmonic)
        max_prom = float(np.max(props["prominences"]))
        strong = peaks[props["prominences"] >= 0.45 * max_prom]
        return float(int(strong[0]) + lo)
    idx = int(np.argmax(segment)) + lo
    return float(idx)


def unwrap_frame(
    img_raw: np.ndarray,
    f: dict,
    scale: float = 1.0,
    interpolation: int = cv2.INTER_CUBIC,
    prefilter: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Unwrap one raw frame using its registration dict ``f``.

    Tracking calls this with defaults (scale=1.0, no prefilter). Mosaic/disc
    rendering passes scale<1 with prefilter=True (Gaussian low-pass before
    shrinking), matching the former build_mosaic.unwrap_frame behavior.
    """
    if prefilter and scale < 1.0:
        img_raw = cv2.GaussianBlur(img_raw, (0, 0), 0.5 * (1.0 / scale - 1.0))
    if "cx" in f:
        return polar_unwrap_raw90(
            img_raw, f["cx"], f["cy"], f["r_min"], f["r_max"], f["r_ref"],
            scale=scale, interpolation=interpolation,
            g1=float(f.get("g1", 0.0)), g2=float(f.get("g2", 0.0)),
        )
    return rotate_full(img_raw, f["angle_deg"], interpolation)
