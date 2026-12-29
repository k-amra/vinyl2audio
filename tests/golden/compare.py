"""Compare golden .npz matrices or .wav audio files.

Usage:
  python tests/golden/compare.py golden.npz candidate.npz
  python tests/golden/compare.py golden.wav candidate.wav --atol 1e-6
  python tests/golden/compare.py golden.npz candidate.npz --ignore-key format_version
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def compare_npz(path_a: Path, path_b: Path, atol: float, ignore: set[str]) -> int:
    with np.load(path_a) as a, np.load(path_b) as b:
        keys_a = set(a.files) - ignore
        keys_b = set(b.files) - ignore
        bad: list[str] = []
        for k in sorted(keys_a | keys_b):
            if k not in keys_a or k not in keys_b:
                bad.append(f"{k} (missing in {'A' if k not in keys_a else 'B'})")
            elif a[k].shape != b[k].shape:
                bad.append(f"{k} (shape {a[k].shape} != {b[k].shape})")
            elif not np.allclose(a[k], b[k], rtol=0, atol=atol, equal_nan=True):
                diff = np.abs(a[k].astype(np.float64) - b[k].astype(np.float64))
                finite = np.isfinite(diff)
                max_d = float(np.max(diff[finite])) if finite.any() else float("nan")
                nan_mm = int(np.sum(np.isnan(a[k]) != np.isnan(b[k])))
                bad.append(f"{k} (max_diff={max_d:.6g}, nan_mismatch={nan_mm})")
    if bad:
        print(f"DIFFERENT ({path_a.name} vs {path_b.name}):")
        for line in bad:
            print(f"  - {line}")
        return 1
    print(f"SAME ({path_a.name} vs {path_b.name}, atol={atol})")
    return 0


def compare_wav(path_a: Path, path_b: Path, atol: float) -> int:
    import soundfile as sf

    xa, sra = sf.read(path_a, dtype="float64", always_2d=True)
    xb, srb = sf.read(path_b, dtype="float64", always_2d=True)
    if sra != srb:
        print(f"DIFFERENT: sample rate {sra} != {srb}")
        return 1
    if xa.shape != xb.shape:
        print(f"DIFFERENT: shape {xa.shape} != {xb.shape}")
        return 1
    diff = xa - xb
    max_d = float(np.max(np.abs(diff))) if diff.size else 0.0
    rms_d = float(np.sqrt(np.mean(diff ** 2))) if diff.size else 0.0
    if max_d > atol:
        print(f"DIFFERENT ({path_a.name} vs {path_b.name}): max_diff={max_d:.6g}, rms_diff={rms_d:.6g}")
        return 1
    print(f"SAME ({path_a.name} vs {path_b.name}, max_diff={max_d:.6g}, atol={atol})")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("golden", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--atol", type=float, default=1e-4)
    p.add_argument("--ignore-key", action="append", default=[])
    args = p.parse_args()

    ext = args.golden.suffix.lower()
    if ext != args.candidate.suffix.lower():
        print(f"DIFFERENT: extension mismatch ({ext} vs {args.candidate.suffix.lower()})")
        return 1
    if ext == ".npz":
        return compare_npz(args.golden, args.candidate, args.atol, set(args.ignore_key))
    if ext == ".wav":
        return compare_wav(args.golden, args.candidate, args.atol)
    print(f"Unsupported file type: {ext}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
