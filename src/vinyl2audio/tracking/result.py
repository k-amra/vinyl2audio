"""Typed container for the tracked groove matrices (``full_matrix.npz``).

Format versions:
  v0 (golden, pre-Phase-3): no ``format_version`` key.
  v1: adds ``format_version = [1]`` (int32). Compare v1 output against golden
  v0 files with ``tests/golden/compare.py --ignore-key format_version``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class TrackingResult:
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    format_version: int = 1

    @classmethod
    def load_npz(cls, path: str | Path) -> TrackingResult:
        with np.load(path) as d:
            arrays = {k: d[k] for k in d.files if k != "format_version"}
            version = int(d["format_version"].reshape(-1)[0]) if "format_version" in d.files else 0
        return cls(arrays=arrays, format_version=version)

    def save_npz(self, path: str | Path) -> None:
        np.savez(
            path,
            **self.arrays,
            format_version=np.array([self.format_version], dtype=np.int32),
        )
