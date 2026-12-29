"""Phase 3 Commit 7: TrackingResult format_version handling."""
from __future__ import annotations

import numpy as np

from vinyl2audio.tracking.result import TrackingResult


def test_roundtrip_preserves_format_version_and_arrays(tmp_path):
    arrays = {"mat_fall": np.arange(6, dtype=np.float32).reshape(2, 3),
              "rev_len": np.array([42], dtype=np.int32)}
    path = tmp_path / "full_matrix.npz"
    TrackingResult(arrays=arrays).save_npz(path)
    loaded = TrackingResult.load_npz(path)
    assert loaded.format_version == 1
    assert set(loaded.arrays) == set(arrays)
    for k, v in arrays.items():
        assert np.array_equal(loaded.arrays[k], v)
    with np.load(path) as d:
        assert "format_version" in d.files


def test_loads_v0_golden_without_format_version(tmp_path):
    path = tmp_path / "golden_v0.npz"
    np.savez(path, mat_fall=np.zeros((2, 2), dtype=np.float32))
    loaded = TrackingResult.load_npz(path)
    assert loaded.format_version == 0
    assert set(loaded.arrays) == {"mat_fall"}
