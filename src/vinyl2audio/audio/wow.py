"""Once-per-turn speed error from an off-centre groove.

The photos are unwrapped about the axis the record was turned on. If the groove
spiral is centred e pixels away from it, the groove's radius swings by +-e once
per turn, and a row of the unwrapped matrix stands for more or less groove
depending on the radius: equal rows are not equal times. Fitting the swing and
re-timing the samples removes it (Fadeyev & Haber 2003 fit the same term).

A warped disc also moves the apparent radius once per turn and cannot be told
apart from this, which is why the correction is off unless asked for.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from vinyl2audio.io import load_json

log = logging.getLogger(__name__)

_WINDOWS = 36  # pieces per turn in which the groove slope is measured


@dataclass(frozen=True)
class OffCentre:
    amp_px: float  # e: the radius swings by +-e
    phase: float  # angle (rad, from matrix row 0) where the radius is largest
    stderr_px: float
    radius_px: float

    @property
    def speed_swing(self) -> float:
        """Peak speed error as a fraction."""
        return self.amp_px / self.radius_px

    @property
    def significant(self) -> bool:
        return self.amp_px > 3.0 * self.stderr_px


def _segments(frames: list[dict], n_cols: int, rev_len: int) -> tuple[np.ndarray, np.ndarray]:
    """(angle position of each frame in rows, id of its camera pose)."""
    ty = np.array([float(f["ty"]) for f in frames])
    height = max(0.0, n_cols - float(ty.max()))
    pose = [(f.get("cx"), f.get("cy")) for f in frames]
    ids = np.cumsum([0] + [int(a != b) for a, b in zip(pose, pose[1:])])
    return (ty + 0.5 * height) % rev_len, ids


def fit_off_centre(walls: list[np.ndarray], rev_len: int, frames: list[dict], r_min: float) -> OffCentre | None:
    """
    Fit the swing from the local *slope* of the tracked walls, so that constant
    offsets between frames or camera poses do not matter. None if too little data.
    """
    finite_cols = np.flatnonzero(np.isfinite(walls[0]).any(axis=0))
    if not len(finite_cols) or rev_len < 40 * _WINDOWS:
        return None
    frame_pos, frame_pose = _segments(frames, int(finite_cols[-1]) + 1, rev_len)

    edges = np.linspace(0, min(rev_len, walls[0].shape[1]), _WINDOWS + 1).astype(int)
    angle, slope, pose = [], [], []
    for lo, hi in zip(edges, edges[1:]):
        slopes = []
        for mat in walls:
            for row in mat[:, lo:hi]:
                ok = np.flatnonzero(np.isfinite(row))
                if len(ok) < 0.8 * (hi - lo):
                    continue
                step = max(1, len(ok) // 400)
                x = ok[::step] - ok.mean()
                slopes.append(float(np.dot(x, row[ok[::step]]) / np.dot(x, x)))
        if not slopes:
            continue
        mid = 0.5 * (lo + hi)
        gap = np.abs((frame_pos - mid + rev_len / 2) % rev_len - rev_len / 2)
        angle.append(2.0 * np.pi * mid / rev_len)
        slope.append(float(np.median(slopes)))
        pose.append(int(frame_pose[int(np.argmin(gap))]))
    if len(angle) < 2 * _WINDOWS // 3:
        return None

    angle_a, slope_a = np.array(angle), np.array(slope)
    used = sorted(set(pose))
    design = np.column_stack(
        [np.cos(angle_a), np.sin(angle_a)] + [np.array([float(p == u) for p in pose]) for u in used])
    weight = np.ones(len(slope_a))
    for _ in range(8):  # Huber weights: a few windows sit on seams or damage
        sw = np.sqrt(weight)
        coef = np.linalg.lstsq(design * sw[:, None], slope_a * sw, rcond=None)[0]
        resid = slope_a - design @ coef
        scale = 1.4826 * float(np.median(np.abs(resid))) + 1e-12
        weight = np.minimum(1.0, 1.345 * scale / (np.abs(resid) + 1e-12))
    dof = max(1, len(slope_a) - design.shape[1])
    cov = np.linalg.pinv((design * weight[:, None]).T @ design) * float(np.sum(weight * resid ** 2) / dof)

    per_row = rev_len / (2.0 * np.pi)  # d(radius)/d(row) -> radius
    cos_part, sin_part = -coef[1] * per_row, coef[0] * per_row
    stderr = per_row * float(np.sqrt(0.5 * (cov[0, 0] + cov[1, 1])))

    radius = r_min + float(np.nanmedian(walls[0][:, : edges[-1] : 50]))
    return OffCentre(float(np.hypot(cos_part, sin_part)), float(np.arctan2(sin_part, cos_part)), stderr, radius)


def retime(x: np.ndarray, rows: np.ndarray, rev_len: int, fit: OffCentre) -> np.ndarray:
    """
    Resample x (one sample per matrix row, at `rows`) to equal time steps.
    A sample at radius r covers r / R of a time step, which integrates to the
    sine below.
    """
    angle = 2.0 * np.pi * rows / rev_len
    when = np.arange(len(x)) + fit.speed_swing * (rev_len / (2.0 * np.pi)) * np.sin(angle - fit.phase)
    wanted = np.arange(np.ceil(when[0]), np.floor(when[-1]) + 1.0)
    source = np.interp(wanted, when, np.arange(len(x), dtype=np.float64))
    return ndimage.map_coordinates(x, source[None, :], order=3, mode="nearest")


def layer_off_centre(cache_layer: Path, walls: list[np.ndarray], rev_len: int) -> OffCentre | None:
    """Fit for one tracked layer; None if its registration has no radius geometry."""
    reg_path = cache_layer / "registration_global.json"
    if not reg_path.is_file():
        return None
    reg = load_json(reg_path)
    if reg.get("r_min") is None or not reg.get("frames"):
        return None
    return fit_off_centre(walls, rev_len, reg["frames"], float(reg["r_min"]))
