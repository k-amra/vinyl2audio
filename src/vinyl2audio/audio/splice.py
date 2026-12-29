from __future__ import annotations

import numpy as np
from vinyl2audio.dsp_utils import fill_nans_1d


import logging

log = logging.getLogger(__name__)


def splice_full_spiral(
    mat: np.ndarray,
    rev_len: int,
    dk: int,
    a_lag: float,
    b_lag: float,
    ov_mid_abs: int,
    fs_native: float,
) -> tuple[np.ndarray, list[int]]:
    """
    Concatenate all spiral revolutions with DC-matched raised-cosine cross-fades.
    Raises RuntimeError instead of silently dropping turns (D6) or shifting phase
    when a groove starts near the splice point.
    """
    k = mat.shape[0]
    if dk > 0:
        order = list(range(0, k, dk))
    elif dk < 0:
        order = list(range(k - 1, -1, dk))
    else:
        return fill_nans_1d(mat[k // 2]), [k // 2]

    fade = max(64, int(fs_native * 0.0025))
    ov_half = fade // 2

    def _span(gi: int) -> tuple[int, int] | None:
        """(first, last) finite row of an edge turn, or None if it is empty or has a long hole."""
        fin = np.flatnonzero(np.isfinite(mat[gi]))
        if len(fin) == 0 or (len(fin) > 1 and int(np.diff(fin).max()) - 1 > 300):
            return None
        return int(fin[0]), int(fin[-1])

    def _anchor(gi: int, r0: int, prev: int) -> int:
        """Sample of turn gi that lines up with the splice row of the turn before it."""
        return int(round(ov_mid_abs - (r0 + rev_len) - (a_lag + b_lag * prev)))

    def _first_ok(gi: int) -> bool:
        # the first turn only has to reach the splice row; it may start late
        sp = _span(gi)
        if sp is None or np.isfinite(mat[gi]).sum() < rev_len // 2:
            return False
        return sp[0] <= ov_mid_abs - 16 and sp[1] >= ov_mid_abs

    def _last_ok(gi: int, prev: int) -> bool:
        # the last turn only has to join the one before it; it may end early
        sp = _span(gi)
        return sp is not None and 0 <= _anchor(gi, sp[0], prev) <= sp[1] - sp[0] - 15

    # Innermost/outermost detected grooves often fall outside frame coverage (tx drift
    # + mask edge). Trim only what cannot be spliced, from both ends; an unusable turn
    # in the interior still raises below (D6: no silent turn drops).
    while len(order) > 1 and not _first_ok(order[0]):
        log.warning(f"    [WARN] skipping incomplete edge turn (groove {order[0]}).")
        order.pop(0)
    def _ends_before_join(gi: int, prev: int) -> bool:
        # a turn that is fine as the last one but stops short of where the next would start
        sp = _span(gi)
        return sp is not None and sp[1] <= ov_mid_abs and _last_ok(gi, prev)

    while len(order) > 1 and (
        not _last_ok(order[-1], order[-2]) or (len(order) > 2 and _ends_before_join(order[-2], order[-3]))
    ):
        log.warning(f"    [WARN] skipping incomplete edge turn (groove {order[-1]}).")
        order.pop()

    segs: list[np.ndarray] = []
    used: list[int] = []
    tail_after_mid = 0

    for idx, gi in enumerate(order):
        is_first = idx == 0
        is_last = idx == len(order) - 1
        row = mat[gi]
        fin = np.where(np.isfinite(row))[0]
        if len(fin) == 0:
            if is_first or is_last:
                log.warning(f"    [WARN] skipping empty edge turn idx={idx} (groove {gi}).")
                continue
            raise RuntimeError(
                f"Turn idx={idx} (groove {gi}) has only 0 finite rows (need >= {rev_len // 2}); refusing silent skip."
            )
        r0, r1 = int(fin[0]), int(fin[-1])
        interior_nans = int(np.sum(~np.isfinite(row[r0 : r1 + 1])))
        if is_first or is_last:
            max_gap = 0
            if interior_nans > 0:
                bad_runs = np.flatnonzero(np.diff((~np.isfinite(row[r0 : r1 + 1])).astype(np.int8), prepend=0, append=0))
                if len(bad_runs) >= 2:
                    max_gap = int(np.max(bad_runs[1::2] - bad_runs[::2]))
            if (not is_last and len(fin) < rev_len // 2) or max_gap > 300:
                log.warning(
                    f"    [WARN] skipping incomplete edge turn idx={idx} (groove {gi}): "
                    f"finite={len(fin)}, max_interior_gap={max_gap} rows."
                )
                continue
        elif len(fin) < rev_len // 2:
            raise RuntimeError(
                f"Turn idx={idx} (groove {gi}) has only {len(fin)} finite rows (need >= {rev_len // 2}); refusing silent skip."
            )
        row_clean = fill_nans_1d(row[r0 : r1 + 1])
        cut_end = int(round(ov_mid_abs - r0))

        if not segs:
            if len(order) == 1:
                segs.append(row_clean.copy())
                used.append(gi)
                break
            if cut_end < 16 or cut_end >= len(row_clean):
                if is_first:
                    log.warning(f"    [WARN] skipping edge turn idx={idx} (groove {gi}): does not cover splice row {ov_mid_abs}.")
                    continue
                raise RuntimeError(
                    f"First turn (groove {gi}) does not cover splice row {ov_mid_abs} (row range {r0}..{r1})."
                )
            cur_end = min(len(row_clean), cut_end + ov_half)
            segs.append(row_clean[:cur_end].copy())
            tail_after_mid = cur_end - cut_end
            used.append(gi)
            continue

        lag_prev = a_lag + b_lag * used[-1]
        c_anchor = int(round(ov_mid_abs - (r0 + rev_len) - lag_prev))
        prev = segs[-1]
        p_anchor = len(prev) - tail_after_mid

        if c_anchor < 0 or c_anchor >= len(row_clean):
            raise RuntimeError(
                f"Turn idx={idx} (groove {gi}) misses splice start (c_anchor={c_anchor}, len={len(row_clean)})."
            )
        if p_anchor < 0 or p_anchor > len(prev):
            raise RuntimeError(
                f"Internal splice error on turn idx={idx} (groove {gi}): p_anchor={p_anchor}, prev_len={len(prev)}."
            )

        # Keep blend strictly symmetric around the aligned anchor -> zero phase shift
        hl = min(ov_half, p_anchor, c_anchor)
        hr = min(ov_half, tail_after_mid, len(row_clean) - c_anchor)
        if hl + hr < 16:
            raise RuntimeError(
                f"Insufficient symmetric overlap on turn idx={idx} (groove {gi}): hl={hl}, hr={hr}."
            )

        prev_ov = prev[p_anchor - hl : p_anchor + hr]
        cur_ov = row_clean[c_anchor - hl : c_anchor + hr]
        dc = float(np.median(prev_ov - cur_ov))
        w = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, hl + hr)))
        blended = (1.0 - w) * prev_ov + w * (cur_ov + dc)

        if is_last:
            cur_end = min(len(row_clean), max(c_anchor + hr, cut_end + ov_half))
            if cut_end > len(row_clean):
                log.warning(f"    [WARN] final turn (groove {gi}) ended {cut_end - len(row_clean)} rows before ov_mid_abs.")
        else:
            if cut_end <= c_anchor + hr or cut_end >= len(row_clean):
                raise RuntimeError(
                    f"Turn idx={idx} (groove {gi}) does not cover next splice row {ov_mid_abs} (c_end={cut_end}, len={len(row_clean)})."
                )
            cur_end = min(len(row_clean), cut_end + ov_half)

        segs[-1] = prev[: p_anchor - hl]
        segs.append(blended)
        segs.append(row_clean[c_anchor + hr : cur_end] + dc)
        tail_after_mid = cur_end - cut_end
        used.append(gi)

    return (np.concatenate(segs) if segs else np.zeros(0, dtype=np.float64)), used
