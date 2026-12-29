from __future__ import annotations

import numpy as np

from vinyl2audio.tracking import dp


def test_dp_viterbi_c_matches_numpy_exact() -> None:
    assert dp._DP_VITERBI_C is not None, "C Viterbi kernel _native/libdp_viterbi.so not built"
    rng = np.random.default_rng(7)
    h, n, ns, reach = 120, 7, 15, 6
    width_s = 2 * reach + 1

    cost = rng.normal(0.0, 0.5, size=(h, n, ns)).astype(np.float32)
    # Inject exact ties in cost to verify strict '<' tie-breaking
    cost[10:20, :, 3] = cost[10:20, :, 7]
    table = rng.uniform(0.0, 2.0, size=(7, width_s)).astype(np.float32)
    table[3, 4] = table[3, 8]
    dg = rng.integers(0, 7, size=(h, n), dtype=np.int32)

    st_np = dp._solve_viterbi_numpy(cost, table, dg, reach)
    st_c = dp._solve_viterbi(cost, table, dg, reach)
    assert np.array_equal(st_c, st_np)


def test_dp_refine_c_matches_numpy_with_partner_width() -> None:
    assert dp._DP_VITERBI_C is not None
    rng = np.random.default_rng(99)
    h, w, k = 150, 120, 3
    grad = rng.uniform(0.0, 1.0, size=(h, w)).astype(np.float32)
    mask = np.full((h, w), 255, dtype=np.uint8)
    guide = np.tile(np.array([30.0, 60.0, 90.0])[:, None], (1, h))
    partner = guide + 12.0
    width = np.full(k, 12.0)

    got = dp.dp_refine(grad, mask, guide, radius=7, partner=partner, width=width)
    saved = dp._DP_VITERBI_C
    try:
        dp._DP_VITERBI_C = None
        ref = dp.dp_refine(grad, mask, guide, radius=7, partner=partner, width=width)
    finally:
        dp._DP_VITERBI_C = saved
    for a, b in zip(got, ref, strict=True):
        assert np.array_equal(a, b, equal_nan=True)
