from __future__ import annotations

import numpy as np
from scipy import ndimage
import warnings
from vinyl2audio.dsp_utils import fill_nans_1d
from vinyl2audio.tracking import constants as _C


def off_picture(
    rot: np.ndarray, mask: np.ndarray, fall: np.ndarray, pitch: float,
    edge_step_min: float = _C.EDGE_STEP_MIN,
) -> np.ndarray:
    """
    Rows where a groove at the right-hand side of the photo is not really there: its
    falling wall is at the picture edge, or the track has no step from bright to dark
    (it is following noise beside the last visible groove).
    """
    k, h = fall.shape
    gone = np.zeros((k, h), dtype=bool)
    valid = mask > 127
    w = mask.shape[1]
    right = w - 1 - np.argmax(valid[:, ::-1], axis=1)  # last picture column of each row
    act = np.flatnonzero(np.isfinite(fall).any(axis=1))
    near = [g for g in act if np.nanmax(fall[g] - right) > -2.0 * pitch]
    if not near:
        return gone
    img = np.sqrt(np.maximum(rot, 0.0))

    def step(g: int, rows: np.ndarray) -> np.ndarray:
        x = np.round(np.nan_to_num(fall[g, rows])).astype(int)
        inside = sum(img[rows, np.clip(x - d, 0, w - 1)] for d in (1, 2, 3))
        outside = sum(img[rows, np.clip(x + d, 0, w - 1)] for d in (2, 3, 4))
        return np.where(np.isfinite(fall[g, rows]), (inside - outside) / 3.0, np.nan)

    rest = np.setdiff1d(act, near)
    sample = np.arange(0, h, 7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        typical = float(np.nanmedian([step(g, sample) for g in (rest if rest.size else act)]))
    rows = np.arange(h)
    for g in near:
        fin = np.isfinite(fall[g])
        strength = ndimage.median_filter(fill_nans_1d(step(g, rows)), 301, mode="nearest")
        at_edge = ndimage.uniform_filter1d((fall[g] > right - 4.0).astype(np.float32), 301, mode="nearest")
        # only where the groove is at the side on that row, not everywhere once it has been
        close = fill_nans_1d(fall[g]) > right - 2.0 * pitch
        bad = ((strength < edge_step_min * typical) | (at_edge > 0.5)) & close
        bad = ndimage.binary_closing(np.pad(bad, 600), structure=np.ones(600))[600:-600]
        lab, _ = ndimage.label(bad)
        for sl in ndimage.find_objects(lab):
            if sl[0].stop - sl[0].start >= 200:
                gone[g, max(sl[0].start - 100, 0) : sl[0].stop + 100] = True
        gone[g] &= fin
    return gone
