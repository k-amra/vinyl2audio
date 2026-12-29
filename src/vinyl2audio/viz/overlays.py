from __future__ import annotations

import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
from pathlib import Path


def save_overlay(out_path: Path, rot: np.ndarray, rise_m: np.ndarray, fall_m: np.ndarray, title: str) -> None:
    h, w = rot.shape
    y0, y1 = max(0, h // 2 - 450), min(h, h // 2 + 450)
    vis = np.clip((rot[y0:y1] - 0.1) / 0.85, 0, 1)
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.imshow(vis, cmap="gray")
    ys = np.arange(y1 - y0)
    for i in range(rise_m.shape[0]):
        ax.plot(rise_m[i, y0:y1], ys, color="cyan", lw=0.6, alpha=0.8)
    for i in range(fall_m.shape[0]):
        ax.plot(fall_m[i, y0:y1], ys, color="orange", lw=0.6, alpha=0.8)
    ax.set_title(title)
    ax.set_xlim(0, w)
    ax.set_ylim(y1 - y0, 0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

def save_spectrogram(out_path: Path, audio: np.ndarray, sr: int, title: str) -> None:
    seg = audio[: min(len(audio), sr * 60)]
    if len(seg) < 2048:
        return
    freqs, times, sxx = signal.spectrogram(
        seg, fs=sr, nperseg=2048, noverlap=1024, scaling="spectrum", mode="psd"
    )
    db = 10.0 * np.log10(np.maximum(sxx, 1e-20))
    vmax = float(np.percentile(db, 99.9))
    fig, ax = plt.subplots(figsize=(12, 4))
    mesh = ax.pcolormesh(times, freqs, db, shading="auto", cmap="magma", vmin=vmax - 80.0, vmax=vmax)
    fig.colorbar(mesh, ax=ax, label="dB (80 dB span)")
    ax.set_ylim(0, min(12_000, sr // 2))
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
