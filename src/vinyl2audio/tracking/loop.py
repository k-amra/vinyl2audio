from __future__ import annotations

import numpy as np
from vinyl2audio.dsp_utils import find_subpixel_lag, find_subpixel_lag_and_corr


import logging

log = logging.getLogger(__name__)


def fit_loop_geometry(mat: np.ndarray, rev_len: int, v_tx: float, median_pitch: float) -> tuple[int, float, float, int]:
    k, n_cols = mat.shape
    ov0 = max(0, rev_len)
    ov1 = min(n_cols, rev_len + 6500)
    if ov1 - ov0 < 300:
        raise RuntimeError(f"Insufficient loop overlap ({ov1 - ov0} px) at rev_len={rev_len}")

    best_dk, best_err, best_ncc, best_vtx = 0, 1e9, -1.0, v_tx
    best_reg_ok = False
    for dk in range(-5, 6):
        if dk == 0:
            continue
        dxs_c, nccs_c, lags_c = [], [], []
        for i in range(k):
            j = i + dk
            if not (0 <= j < k):
                continue
            a = mat[i, ov0:ov1]
            b = mat[j, ov0 - rev_len : ov1 - rev_len]
            m = np.isfinite(a) & np.isfinite(b)
            if m.sum() >= 300:
                dxs_c.append(float(np.median(a[m] - b[m])))
                lag_i, ncc_i = find_subpixel_lag_and_corr(a, b, max_lag=45)
                nccs_c.append(ncc_i)
                lags_c.append(lag_i)
        if len(dxs_c) >= max(10, k // 4):
            vtx_c = float(np.median(dxs_c))
            spread = float(np.median(np.abs(np.array(dxs_c) - vtx_c)))
            med_ncc = float(np.median(nccs_c))
            med_lag = float(np.median(lags_c))
            reg_err = abs(vtx_c - v_tx)
            reg_ok = reg_err <= 0.55 * median_pitch
            log.info(
                f"    [loop check] dk={dk:+d}: med_ncc={med_ncc:+.3f} | med_lag={med_lag:+.2f} | "
                f"spread={spread:.2f} px | v_tx_fit={vtx_c:+.2f} (vs reg {v_tx:+.2f}, diff={reg_err:.1f}"
                f"{'' if reg_ok else ' REJ'}) ({len(dxs_c)} grooves)"
            )
            better_reg = reg_ok and not best_reg_ok
            same_reg = reg_ok == best_reg_ok
            if better_reg or (same_reg and ((med_ncc > best_ncc + 0.05) or (abs(med_ncc - best_ncc) <= 0.05 and spread < best_err))):
                best_reg_ok = reg_ok
                best_ncc = med_ncc
                best_err = spread
                best_dk = dk
                best_vtx = vtx_c

    if not best_reg_ok:
        log.warning(f"    [WARN] No loop candidate agreed with reg v_tx={v_tx:+.2f} within 0.55*pitch; picked dk={best_dk:+d} by NCC.")
    if best_dk == 0 or best_ncc < 0.25 or best_err > 0.75 * median_pitch:
        raise RuntimeError(f"Loop closure failed to lock cleanly (best dk={best_dk:+d}, ncc={best_ncc:+.3f}, spread={best_err:.2f} px).")
    log.info(f"    [loop lock] dk={best_dk:+d}, v_tx_fit={best_vtx:+.2f} px (reg v_tx={v_tx:+.2f}), med_ncc={best_ncc:+.3f}, spread={best_err:.2f} px")

    ks, lags = [], []
    for i in range(k):
        j = i + best_dk
        if not (0 <= j < k):
            continue
        a = mat[i, ov0:ov1]
        b = mat[j, ov0 - rev_len : ov1 - rev_len] + best_vtx
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() >= 300:
            lag = find_subpixel_lag(a, b, max_lag=45)
            if abs(lag) < 44.0:
                ks.append(float(i))
                lags.append(lag)

    if len(ks) < 2:
        raise RuntimeError(f"Too few valid loop lag measurements ({len(ks)}) for dk={best_dk:+d}.")

    ks_a, lags_a = np.array(ks), np.array(lags)
    p1 = np.polyfit(ks_a, lags_a, 1)
    resid = np.abs(lags_a - np.polyval(p1, ks_a))
    inl = resid < max(1.5, float(np.median(resid)) * 2.5)
    p = np.polyfit(ks_a[inl], lags_a[inl], 1) if inl.sum() >= 10 else p1
    b_slope, a_int = float(p[0]), float(p[1])
    rms = float(np.sqrt(np.mean((lags_a[inl] - np.polyval(p, ks_a[inl])) ** 2)))
    log.info(f"    [loop fit] dk={best_dk:+d} | err={best_err:.2f} px | lag(k)={a_int:+.2f} {b_slope:+.4f}*k (rms={rms:.2f} px across {int(inl.sum())} inliers)")
    return best_dk, a_int, b_slope, int((ov0 + ov1) // 2)
