"""Measurements of the decoded audio for the HTML report."""
from __future__ import annotations

import base64
import html
import json
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

SCOPE_RATE = 4000  # Hz, for the waveform pictures in the page
_BANDS = 31.5 * 2.0 ** (np.arange(0, 109) / 12.0)  # 1/12 octave, 31.5 Hz to 16 kHz

# colour slot per kind of version, so a kind keeps its colour from layer to layer
_SLOTS = {"mono_best": 1, "mono_best_nodenoise": 2, "nn": 3, "stereo": 4,
          "falling": 5, "rising": 6, "mono_avg": 7, "eq": 8}


def variant(wav: Path, prefix: str) -> str:
    """'mono_best' from 'outer_full_mono_best.wav' with prefix 'outer_full_'."""
    return wav.stem[len(prefix):] if wav.stem.startswith(prefix) else wav.stem


def slot(name: str) -> int:
    if name in _SLOTS:
        return _SLOTS[name]
    for suffix in ("nn", "eq"):
        if name.endswith("_" + suffix):
            return _SLOTS[suffix]
    return 0


def _db(value: float) -> float:
    return float(20.0 * np.log10(max(value, 1e-6)))


def analyse(wav: Path) -> dict | None:
    """Levels and average spectrum of one WAV file; None if it is too short."""
    audio, sr = sf.read(wav, dtype="float32", always_2d=True)
    n, channels = audio.shape
    block = int(0.05 * sr)
    if n < 4 * block:
        return None
    mono = audio.mean(axis=1)
    rms = np.sqrt(np.mean(mono[: n // block * block].reshape(-1, block).astype(np.float64) ** 2, axis=1))
    quiet, loud = np.percentile(rms, [5, 95])

    freq, power = signal.welch(mono, fs=sr, nperseg=min(8192, n))
    edge = 2.0 ** (1.0 / 24.0)
    bands = []
    for centre in _BANDS:
        if centre > 0.98 * sr / 2:
            break
        inside = (freq >= centre / edge) & (freq < centre * edge)
        value = power[inside].mean() if inside.any() else np.interp(centre, freq, power)
        bands.append(10.0 * np.log10(max(float(value), 1e-14)))
    return {
        "seconds": n / sr, "sr": sr, "channels": channels,
        "peak_db": _db(float(np.abs(audio).max())),
        "rms_db": _db(float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))),
        "quiet_db": _db(float(quiet)), "range_db": _db(float(loud)) - _db(float(quiet)),
        "bands": bands,
    }


def scope_data(wav: Path) -> dict | None:
    """The whole file at SCOPE_RATE as base64 signed bytes, scaled to its own peak."""
    audio, sr = sf.read(wav, dtype="float32", always_2d=True)
    if len(audio) < sr // 10:
        return None
    step = gcd(SCOPE_RATE, sr)
    up, down = SCOPE_RATE // step, sr // step
    if audio.shape[1] >= 2:
        left = signal.resample_poly(audio[:, 0], up, down)
        right = signal.resample_poly(audio[:, 1], up, down)
        top = float(np.percentile(np.maximum(np.abs(left), np.abs(right)), 99.9)) or 1.0
        def _enc(a: np.ndarray) -> str:
            return base64.b64encode(np.clip(np.round(a / top * 127.0), -127, 127).astype(np.int8).tobytes()).decode()
        return {"rate": SCOPE_RATE, "left": _enc(left), "right": _enc(right)}
    small = signal.resample_poly(audio[:, 0], up, down)
    top = float(np.percentile(np.abs(small), 99.9)) or 1.0
    ints = np.clip(np.round(small / top * 127.0), -127, 127).astype(np.int8)
    return {"rate": SCOPE_RATE, "data": base64.b64encode(ints.tobytes()).decode()}


def _level(db: float) -> str:
    return f"{round(db, 1) + 0.0:.1f}"  # never "-0.0"


def versions_table(entries: list[tuple[str, dict]]) -> str:
    """One row of levels per version."""
    head = ("version", "length", "channels", "peak", "average level", "quiet parts", "loud minus quiet")
    rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in (
            name, f"{int(s['seconds']) // 60}:{s['seconds'] % 60:04.1f}", str(s["channels"]),
            f"{_level(s['peak_db'])} dBFS", f"{_level(s['rms_db'])} dBFS", f"{_level(s['quiet_db'])} dBFS",
            f"{s['range_db']:.1f} dB")) + "</tr>"
        for name, s in entries)
    return ("<table class='nums versions scroll' tabindex='0'><tr>" + "".join(f"<th>{h}</th>" for h in head) + f"</tr>{rows}</table>"
            "<p class='dim'>Quiet parts is the level of the quietest twentieth of the recording, mostly "
            "hiss and surface noise. A larger loud-minus-quiet figure usually means less noise, "
            "but filtering changes it too, so trust your ears first.</p>")


def _aligned(entries: list[tuple[str, dict]]) -> list[tuple[str, np.ndarray]]:
    """Band levels shifted so every version agrees with the first one between 200 Hz and 2 kHz."""
    middle = (_BANDS >= 200) & (_BANDS <= 2000)
    ref = np.array(entries[0][1]["bands"])
    top = ref.max()
    level = ref[middle[: len(ref)]].mean()
    out = []
    for name, s in entries:
        bands = np.array(s["bands"])
        out.append((name, bands - bands[middle[: len(bands)]].mean() + level - top))
    return out


def spectrum_chart(entries: list[tuple[str, dict]], shown: tuple[str, ...], cutoffs: tuple[float, float] | None = None) -> str:
    """Average spectrum of each version as an SVG line chart with a clickable legend."""
    if not entries:
        return ""
    lines = _aligned(entries)
    width, height, left, right, top, bottom = 900, 380, 56, 26, 14, 34
    y_top = 10.0 * np.ceil(max(float(v.max()) for _, v in lines) / 10.0)
    y_bottom = y_top - 60.0
    lo, hi = np.log10(_BANDS[0]), np.log10(_BANDS[-1])

    def x(f: float) -> float:
        return left + (np.log10(f) - lo) / (hi - lo) * (width - left - right)

    def y(db: float) -> float:
        return top + (y_top - max(db, y_bottom)) / (y_top - y_bottom) * (height - top - bottom)

    grid = []
    for db in np.arange(y_bottom, y_top + 1, 10):
        grid.append(f"<line class='grid' x1='{left}' x2='{width - right}' y1='{y(db):.1f}' y2='{y(db):.1f}'/>"
                    f"<text x='{left - 6}' y='{y(db) + 4:.1f}' text-anchor='end'>{db:.0f}</text>")
    for f, label in ((50, "50"), (100, "100"), (200, "200"), (500, "500"), (1000, "1k"),
                     (2000, "2k"), (5000, "5k"), (10000, "10k")):
        grid.append(f"<line class='grid' x1='{x(f):.1f}' x2='{x(f):.1f}' y1='{top}' y2='{height - bottom}'/>"
                    f"<text x='{x(f):.1f}' y='{height - 10}' text-anchor='middle'>{label}</text>")
    if cutoffs:
        for cf, lbl in zip(cutoffs, ("HP", "LP")):
            if cf and _BANDS[0] <= cf <= _BANDS[-1]:
                grid.append(f"<line class='cut' x1='{x(cf):.1f}' x2='{x(cf):.1f}' y1='{top}' y2='{height - bottom}'/>"
                            f"<text x='{x(cf) + 3:.1f}' y='{top + 11}' text-anchor='start'>{lbl} {cf:g}</text>")

    paths, legend = [], []
    for name, values in lines:
        points = " ".join(f"{x(f):.1f},{y(float(v)):.1f}" for f, v in zip(_BANDS, values))
        on = name in shown
        cls = f"s{slot(name)}"
        paths.append(f"<polyline class='{cls}' data-name='{html.escape(name)}' points='{points}'"
                     f"{'' if on else ' style=' + chr(34) + 'display:none' + chr(34)}/>")
        legend.append(f"<label class='key {cls}'><input type='checkbox' data-name='{html.escape(name)}'"
                      f"{' checked' if on else ''}><i></i>{html.escape(name)}</label>")

    data = {"left": left, "right": width - right, "top": top, "bottom": height - bottom, "width": width,
            "freq": [round(float(f)) for f in _BANDS[: max(len(v) for _, v in lines)]],
            "series": {name: [round(float(v), 1) for v in values] for name, values in lines}}
    return (
        f"<div class='chart' data-chart='{html.escape(json.dumps(data), quote=True)}'>"
        f"<div class='legend'>{''.join(legend)}</div>"
        f"<svg viewBox='0 0 {width} {height}' role='img' aria-label='Average spectrum of each version'>"
        f"{''.join(grid)}{''.join(paths)}<line class='cross' y1='{top}' y2='{height - bottom}'/></svg>"
        "<div class='tip' hidden></div></div>"
        "<p class='dim'>Average level by frequency (Hz), in dB, with the versions lined up between "
        "200 Hz and 2 kHz so that their shapes can be compared. Tick a name to show it.</p>")
