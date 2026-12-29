"""Phase 3 Commit 6: non-default tracking params must reach extracted submodules."""
from __future__ import annotations

import numpy as np

from vinyl2audio.tracking.offpicture import off_picture
from vinyl2audio.tracking.repair import repair_walls, width_faults


def _width_fault_arrays(n: int = 5000):
    rise = np.full(n, 50.0)
    fall = np.full(n, 63.0)
    fall[2000:2400] = 67.0  # width 17 vs 13: fault of 4 px (> 3.5 default, < 5.0)
    return rise, fall


def test_width_faults_honors_threshold_params():
    rise, fall = _width_fault_arrays()
    bad_r, bad_f, _ = width_faults(rise, fall)
    assert bad_r.any() or bad_f.any()  # 4 px fault exceeds default 3.5 px
    bad_r2, bad_f2, _ = width_faults(rise, fall, width_fault_px=5.0, width_step_px=5.0)
    assert not bad_r2.any() and not bad_f2.any()  # 4 px fault below relaxed thresholds



def test_repair_walls_threads_width_params():
    rise, fall = _width_fault_arrays()
    r2 = np.tile(rise, (2, 1))
    f2 = np.tile(fall, (2, 1))
    dis = np.zeros_like(r2, dtype=bool)
    _, _, pr_default, pf_default = repair_walls(r2.copy(), f2.copy(), dis, dis)
    _, _, pr_relaxed, pf_relaxed = repair_walls(
        r2.copy(), f2.copy(), dis, dis, width_fault_px=5.0, width_step_px=5.0)
    assert pf_default > pf_relaxed
    assert pr_relaxed == 0.0 and pf_relaxed == 0.0


def test_off_picture_honors_edge_step_min():
    rot = np.zeros((300, 50), dtype=np.float32)
    rot[:, :27] = 1.0  # bright inside, dark outside a groove at x=25
    mask = np.full((300, 50), 255, dtype=np.uint8)
    fall = np.full((2, 300), 25.0)
    fall[1] = 40.0  # near picture edge but no real step there
    gone_default = off_picture(rot, mask, fall, pitch=13.0)
    gone_zero = off_picture(rot, mask, fall, pitch=13.0, edge_step_min=0.0)
    assert gone_default[1].any()
    assert not gone_zero[1].any()
