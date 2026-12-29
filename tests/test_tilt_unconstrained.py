from __future__ import annotations

import numpy as np

from vinyl2audio.registration.tilt import fit_global


def test_fit_global_keeps_zero_pair_segment_fixed() -> None:
    rng = np.random.default_rng(42)
    h_rot, w_rot = 4000, 3000
    cx_true, cy_true = -13800.0, 3600.0
    r_ref = 16000.0

    # Synthetic clean intra-segment pair for segment 1 only (segment 0 has zero pairs).
    rs = np.linspace(r_ref - 1000.0, r_ref + 1000.0, 40)
    ta = np.linspace(-0.08, 0.08, 40)
    dr_true, dth_true = 4.0, 0.15
    rb = rs - dr_true
    tb = ta - dth_true

    ua = cx_true + rs * np.cos(ta)
    va = cy_true + rs * np.sin(ta)
    ub = cx_true + rb * np.cos(tb)
    vb = cy_true + rb * np.sin(tb)
    noise = rng.normal(0.0, 0.05, size=ua.shape)

    pair = {
        "seg": 1,
        "label": "1->2",
        "ua": ua,
        "va": va,
        "ub": ub + noise,
        "vb": vb + noise,
        "xa": rs,
        "xb": rb,
        "ya": ta * r_ref,
        "ya_ref": ta * r_ref,
        "yb": tb * r_ref,
        "dr_init": dr_true,
        "dth_init": dth_true,
    }
    meta = {
        "h_rot": h_rot,
        "w_rot": w_rot,
        "r_ref": r_ref,
        "cx_init": [-13944.8, -13944.8],
        "cy_init": [3095.3, 3622.0],
    }

    res = fit_global(meta, [pair], segs=[0, 1], fit_cx=True, fit_cy=True, fit_tilt=True, fit_k1=False)
    assert res["cxs"][0] == meta["cx_init"][0]
    assert res["cys"][0] == meta["cy_init"][0]
