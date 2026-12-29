"""Match the tone of the decoded audio to a reference release of the same music.

The long-term average spectrum equaliser (Stockham's method, as used to start
BABE-2, Moliner et al. 2024, arXiv:2403.18636). It only changes the balance of
frequencies that are already there; nothing is generated.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from vinyl2audio.io import PipelineError

log = logging.getLogger(__name__)

_NFFT = 8192
_TAPS = 8191


def average_spectrum(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(frequencies, mean power) over the frames that are not near silence."""
    nfft = min(_NFFT, len(x))
    f, _, spec = signal.stft(x, fs=sr, nperseg=nfft, noverlap=nfft // 2, boundary=None, padded=False)
    power = np.abs(spec) ** 2
    energy = power.sum(axis=0)
    loud = energy > 1e-4 * np.percentile(energy, 95)
    if not loud.any():
        raise PipelineError("the audio is silent; there is no spectrum to match")
    return f, power[:, loud].mean(axis=1)


def _third_octave(f: np.ndarray, power: np.ndarray, centres: np.ndarray) -> np.ndarray:
    return np.array([power[(f >= c * 2 ** (-1 / 6)) & (f <= c * 2 ** (1 / 6))].mean() for c in centres])


def matching_curve(
    recording: list[tuple[np.ndarray, int]],
    reference: tuple[np.ndarray, int],
    low_hz: float,
    high_hz: float,
    max_db: float,
) -> tuple[np.ndarray, np.ndarray]:
    """(frequencies, gain in dB) that bring the recording's average spectrum to the reference's."""
    centres = low_hz * 2 ** (np.arange(int(np.log2(high_hz / low_hz) * 6) + 1) / 6)

    def bands(x: np.ndarray, sr: int) -> np.ndarray:
        return _third_octave(*average_spectrum(x, sr), centres)

    ours = np.mean([bands(x / (np.std(x) + 1e-12), sr) for x, sr in recording], axis=0)
    theirs = bands(*reference)
    db = 10.0 * np.log10((theirs + 1e-20) / (ours + 1e-20))
    db -= np.median(db)  # shape only, not loudness
    return centres, np.clip(db, -max_db, max_db)


def equalise(x: np.ndarray, sr: int, centres: np.ndarray, gain_db: np.ndarray) -> np.ndarray:
    """Linear-phase filter with the given curve; no change below it or well above it. Keeps the RMS level."""
    f = np.concatenate(([0.0, centres[0] / 1.26], centres, [centres[-1] * 1.26, sr / 2]))
    db = np.concatenate(([0.0, 0.0], gain_db, [0.0, 0.0]))
    grid = np.linspace(0.0, sr / 2, 4097)
    curve = 10.0 ** (np.interp(np.log2(grid + 1.0), np.log2(f + 1.0), db) / 20.0)
    taps = signal.firwin2(_TAPS, grid, curve, fs=sr)
    y = signal.fftconvolve(x, taps)[_TAPS // 2:_TAPS // 2 + len(x)]
    return y * (np.std(x) / (np.std(y) + 1e-12))


def output_path(src: Path) -> Path:
    return src.with_name(f"{src.stem}_eq.wav")


def match_files(
    sources: list[Path], reference: Path, low_hz: float, high_hz: float, max_db: float = 9.0
) -> list[Path]:
    """One curve from all sources together, applied to each; writes <name>_eq.wav."""
    def read(path: Path) -> tuple[np.ndarray, int]:
        data, sr = sf.read(path, dtype="float64", always_2d=True)
        return data.mean(axis=1), sr

    centres, gain_db = matching_curve([read(p) for p in sources], read(reference), low_hz, high_hz, max_db)
    log.info("  curve: %s", "  ".join(f"{c:.0f} Hz {g:+.1f}" for c, g in zip(centres[::6], gain_db[::6])))
    written = []
    for src in sources:
        data, sr = sf.read(src, dtype="float64", always_2d=True)
        out = np.stack([equalise(data[:, c], sr, centres, gain_db) for c in range(data.shape[1])], axis=1)
        peak = float(np.max(np.abs(out)))
        if peak > 0.999:
            out *= 0.999 / peak
        dst = output_path(src)
        sf.write(dst, out, sr, subtype="PCM_24")
        written.append(dst)
    return written
