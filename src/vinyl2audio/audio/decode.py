from __future__ import annotations

import numpy as np
import soundfile as sf

from pathlib import Path

from vinyl2audio.io import PipelineError
from vinyl2audio.settings import Project
from vinyl2audio.audio.denoise import denoise
from vinyl2audio.audio.filters import RIAA_US, dsp_chain, resample_exact
from vinyl2audio.audio.splice import splice_full_spiral
from vinyl2audio.audio.stereo import best_mono, narrow_low_side, norm_peak
from vinyl2audio.audio.wow import layer_off_centre, retime
from vinyl2audio.viz.overlays import save_spectrogram


import logging

log = logging.getLogger(__name__)


def _parse_profile(text: str | None) -> tuple[float, float] | None:
    if not text:
        return None
    a, b = (float(v) for v in text.split(":"))
    return a, b


def decode_full(layer: str, args, project: Project | None = None) -> None:
    cache_dir = project.cache_dir if project is not None else Path("cache")
    out_dir = project.out_dir if project is not None else Path("output")
    debug_dir = project.debug_dir if project is not None else Path("debug")
    npz_path = cache_dir / layer / "full_matrix.npz"
    if not npz_path.exists():
        hint = str(project.root / "project.toml") if project is not None else "<project.toml>"
        raise PipelineError(f"Missing {npz_path}; run `vinyl2audio track {hint} --layer {layer}` first.")
    d = np.load(npz_path)
    mat_rise = d["mat_rise"].astype(np.float64)
    mat_fall = d["mat_fall"].astype(np.float64)
    rev_len = int(d["rev_len"][0])
    rise_ok = bool(d["rise_ok"][0]) if "rise_ok" in d else True
    fs_native = rev_len / (60.0 / args.rpm)
    sr = project.output_sr if project is not None else 48000
    profile = _parse_profile(args.noise_profile)
    decrackle_k = args.decrackle_k if args.decrackle_k is not None else 0.7 * args.declick_k

    if rise_ok:
        both = np.isfinite(mat_rise) & np.isfinite(mat_fall)
        mat_rise = np.where(both, mat_rise, np.nan)
        mat_fall = np.where(both, mat_fall, np.nan)

    log.info(f"\n=== Decoding FULL continuous spiral: '{layer}' | rev_len={rev_len} px @ {args.rpm:.2f} RPM -> fs_native={fs_native:.1f} px/s ===")
    out_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    off = layer_off_centre(cache_dir / layer, [mat_fall, mat_rise] if rise_ok else [mat_fall], rev_len)
    correct = bool(getattr(args, "correct_wow", False))
    if off is not None:
        log.info(
            f"  off-centre : {off.amp_px:.1f} +- {off.stderr_px:.1f} px at radius {off.radius_px:.0f} px -> "
            f"speed swings +-{100 * off.speed_swing:.3f}% once per turn"
            + ("" if off.significant else " (too uncertain to act on)")
            + (" [correcting]" if correct and off.significant else "")
        )
    elif correct:
        log.warning("    [WARN] correct_wow: could not measure the groove centre; not correcting.")
    near_k = getattr(args, "declick_near_k", None)
    near_ms = getattr(args, "declick_near_ms", 2.0)
    eq_us = tuple(getattr(args, "playback_eq_us", RIAA_US))

    def _wall(mat: np.ndarray, suffix: str) -> tuple[np.ndarray, int]:
        dk, a, b, mid = (d[f"{n}_{suffix}"][0] for n in ("dk", "a", "b", "ov_mid"))
        raw, used = splice_full_spiral(mat, rev_len, int(dk), float(a), float(b), int(mid), fs_native)
        if correct and off is not None and off.significant:
            first_row = int(np.flatnonzero(np.isfinite(mat[used[0]]))[0]) if int(dk) else 0
            raw = retime(raw, first_row + np.arange(len(raw)), rev_len, off)
        if args.reverse:
            raw = raw[::-1]  # playback order before any filtering
        vel = dsp_chain(
            raw, fs_native, args.highpass, args.lowpass, args.declick_k, not args.no_declick, decrackle_k,
            near_k, near_ms, eq_us,
        )
        return resample_exact(vel, fs_native, sr), len(used)

    # remove this layer's earlier WAVs: a mono-only run writes fewer files, and join
    # would otherwise pick up audio from a previous run
    for old in out_dir.glob(f"{layer}_full_*.wav"):
        old.unlink()

    def _write(name: str, data: np.ndarray) -> None:
        sf.write(out_dir / f"{layer}_full_{name}.wav", data, sr, subtype="PCM_24")

    log.info("  [falling]")
    fall, n_used = _wall(mat_fall, "f")
    fall_dn = denoise(fall, sr, args.denoise_db, profile)
    out_f = norm_peak(fall_dn)
    _write("falling", out_f)
    log.info(f"  falling: {len(out_f)/sr:.1f} s ({n_used}/{mat_fall.shape[0]} grooves)")
    save_spectrogram(
        debug_dir / f"{layer}_full_spectrogram.png", out_f, sr,
        f"{layer} FULL falling (lp={args.lowpass:.0f} Hz, hp={args.highpass:.0f} Hz, denoise={args.denoise_db:.0f} dB)",
    )
    if not rise_ok:
        if project is not None and project.audio.default_output != "falling":
            log.warning(
                f"    [WARN] no stereo walls, so '{project.audio.default_output}' was not written; "
                "set [audio] default_output = \"falling\" to join this layer."
            )
        return

    log.info("  [rising]")
    rise, n_used = _wall(mat_rise, "r")
    n = min(len(rise), len(fall))
    rise, fall = rise[:n], fall[:n]
    rise_dn = denoise(rise, sr, args.denoise_db, profile)
    _write("rising", norm_peak(rise_dn))
    log.info(f"  rising : {n/sr:.1f} s ({n_used}/{mat_rise.shape[0]} grooves)")

    corr = float(np.corrcoef(rise, fall)[0, 1])
    lr_db = 20.0 * np.log10((np.std(rise) + 1e-12) / (np.std(fall) + 1e-12))

    left, right = narrow_low_side(rise_dn, fall_dn[:n], sr, args.side_highpass)  # L=inner, R=outer wall
    _write("stereo", norm_peak(np.stack([left, right], axis=1)))
    _write("mono_avg", norm_peak(0.5 * (left + right)))
    mix = best_mono(rise, fall, sr)
    _write("mono_best", norm_peak(denoise(mix, sr, args.denoise_db, profile)))
    _write("mono_best_nodenoise", norm_peak(mix))
    log.info(f"  stereo : {n/sr:.1f} s | L/R corr={corr:+.3f} | L/R bal={lr_db:+.2f} dB")
