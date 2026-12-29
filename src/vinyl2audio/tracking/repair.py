from __future__ import annotations

import numpy as np
from scipy import ndimage
from vinyl2audio.dsp_utils import ar_fit, fill_nans_1d, limit_runs, lsar_interpolate
from vinyl2audio.tracking import constants as _C


def width_faults(
    rise: np.ndarray, fall: np.ndarray, max_run: int = 2000,
    width_fault_px: float = _C.WIDTH_FAULT_PX, width_step_px: float = _C.WIDTH_STEP_PX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    A real groove cannot change width by several pixels for a fraction of a
    millisecond, so such a stretch means a wall was mistracked. Blame the wall that
    jumps at the ends of the stretch. Returns (bad_rise, bad_fall, expected_width).
    """
    n = len(rise)
    width = fall - rise
    ref = ndimage.median_filter(width[::4], 301, mode="nearest")
    ref = np.interp(np.arange(n), np.arange(0, n, 4), ref)
    off = np.abs(width - ref)
    loose = ndimage.binary_closing(off > 2.5, structure=np.ones(17))
    lab, _ = ndimage.label(loose)
    spans = [sl[0] for sl in ndimage.find_objects(lab) if off[sl[0]].max() > width_fault_px]
    bad_r = np.zeros(n, dtype=bool)
    bad_f = np.zeros(n, dtype=bool)
    in_span = np.zeros(n, dtype=bool)
    for sl in spans:
        s, e = max(sl.start - 2, 0), min(sl.stop + 2, n)
        if e - s > max_run or s < 24 or e > n - 24:
            continue
        in_span[s:e] = True
        jump = []
        for x in (rise, fall):
            ends = [np.abs(x[t - 8 : t + 17] - x[t - 16 : t + 9]).max() for t in (s, e - 1) if 16 <= t <= n - 17]
            jump.append(float(np.mean(ends)) if ends else 0.0)
        if min(jump) > min(2.5, 0.6 * max(jump)):  # both moved, or no clear culprit
            bad_r[s:e] = bad_f[s:e] = True
        elif jump[0] > jump[1]:
            bad_r[s:e] = True
        else:
            bad_f[s:e] = True
    # short steps: the wall that jumped on its own is the wrong one (real modulation moves both)
    ref_s = ndimage.median_filter(width, 101, mode="nearest")
    lab_s, _ = ndimage.label(ndimage.binary_closing(np.abs(width - ref_s) > width_step_px, structure=np.ones(9)))
    for sl in ndimage.find_objects(lab_s):
        s, e = sl[0].start - 1, sl[0].stop + 1
        if e - s > 60 or s < 24 or e > n - 24 or in_span[s:e].any():
            continue
        jr, jf = (max(np.ptp(x[s - 2 : s + 4]), np.ptp(x[e - 4 : e + 2])) for x in (rise, fall))
        if jf > width_step_px and jr < 0.5 * jf:
            bad_f[s:e] = in_span[s:e] = True
        elif jr > width_step_px and jf < 0.5 * jr:
            bad_r[s:e] = in_span[s:e] = True
    expect = width if not in_span.any() else np.interp(np.arange(n), np.flatnonzero(~in_span), width[~in_span])
    return bad_r, bad_f, expect

def repair_walls(
    rise: np.ndarray, fall: np.ndarray, dis_r: np.ndarray, dis_f: np.ndarray, max_run: int = 500,
    width_fault_px: float = _C.WIDTH_FAULT_PX, width_step_px: float = _C.WIDTH_STEP_PX,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Find places where one wall is implausible (short excursion, impossible width
    change, photos that disagree) and rebuild them with an AR model of that wall.
    """
    out_r, out_f = rise.copy(), fall.copy()
    n_bad = np.zeros(2)
    n_all = np.zeros(2)
    for g in range(rise.shape[0]):
        fin = np.flatnonzero(np.isfinite(rise[g]) & np.isfinite(fall[g]))
        if fin.size < 2000:
            continue
        a, b = int(fin[0]), int(fin[-1]) + 1
        walls = [fill_nans_1d(rise[g, a:b]), fill_nans_1d(fall[g, a:b])]
        flags = []
        for x in walls:
            dev = np.abs(x - ndimage.median_filter(x, 31, mode="nearest"))
            local = 1.4826 * ndimage.uniform_filter1d(np.minimum(dev, 2.0), 801, mode="nearest")
            flags.append(dev > np.maximum(2.5, 6.0 * local))
        bad_r, bad_f, expect = width_faults(walls[0], walls[1], width_fault_px=width_fault_px, width_step_px=width_step_px)
        flags[0] |= bad_r
        flags[1] |= bad_f
        fixed = []
        for side, (x, bad, dst) in enumerate(zip(walls, flags, (out_r, out_f))):
            # limit each source on its own: a long stretch where photos disagree must not
            # take a short, clear glitch inside it over the length limit
            dis = (dis_r, dis_f)[side][g, a:b]
            bad = limit_runs(ndimage.binary_dilation(bad, iterations=2), max_run) | limit_runs(
                ndimage.binary_dilation(dis, iterations=2), max_run
            )
            bad[:64] = False
            bad[-64:] = False
            n_all[side] += len(x)
            n_bad[side] += int(bad.sum())
            if not bad.any():
                fixed.append(x)
                continue
            filled = x.copy()
            good = np.flatnonzero(~bad)
            idx = np.flatnonzero(bad)
            filled[idx] = np.interp(idx, good, x[good])
            trend = ndimage.uniform_filter1d(filled, 501, mode="nearest")
            resid = x - trend
            rebuilt = resid.copy()
            block = 16384
            for s0 in range(0, len(x), block):
                lo, hi = max(0, s0 - 600), min(len(x), s0 + block + 600)
                if not bad[lo:hi].any():
                    continue
                model = ar_fit((filled - trend)[lo:hi], 32)
                part = lsar_interpolate(resid[lo:hi], bad[lo:hi], model)
                stop = min(len(x), s0 + block)
                rebuilt[s0:stop] = part[s0 - lo : stop - lo]
            new = np.where(bad, rebuilt + trend, x)
            fixed.append(new)
        # where only one wall failed, the other one still carries the modulation
        only_r, only_f = bad_r & ~bad_f, bad_f & ~bad_r
        fixed[0] = np.where(only_r, fixed[1] - expect, fixed[0])
        fixed[1] = np.where(only_f, fixed[0] + expect, fixed[1])
        for new, dst in zip(fixed, (out_r, out_f)):
            row = dst[g, a:b]
            row[np.isfinite(row)] = new[np.isfinite(row)]
    pct = 100.0 * n_bad / np.maximum(n_all, 1)
    return out_r, out_f, float(pct[0]), float(pct[1])
