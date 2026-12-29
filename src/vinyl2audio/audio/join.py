from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from scipy import signal
import soundfile as sf

from vinyl2audio import legacy_config as config
from vinyl2audio.audio.stereo import norm_peak
from vinyl2audio.io import PipelineError
from vinyl2audio.settings import default_project_path, load_project


import logging

log = logging.getLogger(__name__)


def _load_wav(path: Path) -> tuple[np.ndarray, int]:
    x, sr = sf.read(str(path), dtype="float64")
    if x.ndim == 1:
        return x[:, None], sr
    return x, sr


def _to_mono_hp(x: np.ndarray, sr: int, lo_hz: float = 100.0, hi_hz: float = 4000.0) -> np.ndarray:
    m = x.mean(axis=1)
    sos = signal.butter(4, [lo_hz, min(hi_hz, sr * 0.42)], btype="bandpass", fs=sr, output="sos")
    y = signal.sosfiltfilt(sos, m)
    return y - np.mean(y)


def find_audio_overlap(
    a_hp: np.ndarray,
    b_hp: np.ndarray,
    sr: int,
    max_ov_sec: float = 60.0,
    min_ov_sec: float = 2.0,
) -> dict:
    """
    Find exact overlap duration (samples) where tail of A matches head of B.
    correlate(t_seg, h_seg) at lag = L_a - ov equals dot(t_seg[-ov:], h_seg[:ov]).
    """
    l_a = min(len(a_hp), int(round(max_ov_sec * sr)))
    l_b = min(len(b_hp), int(round(max_ov_sec * sr)))
    min_ov = max(sr // 2, int(round(min_ov_sec * sr)))
    max_ov = min(l_a, l_b)
    if max_ov <= min_ov:
        return {"found": False, "reason": "signals shorter than min_ov"}

    t_seg = a_hp[-l_a:]
    h_seg = b_hp[:l_b]
    corr = signal.correlate(t_seg, h_seg, mode="full", method="fft")
    lags = signal.correlation_lags(l_a, l_b, mode="full")

    # Convert lag -> overlap ov = l_a - lag, keep ov in [min_ov, max_ov]
    ovs = l_a - lags
    keep = (ovs >= min_ov) & (ovs <= max_ov)
    ck = corr[keep]
    ov_k = ovs[keep]

    ea_cum = np.cumsum(t_seg[::-1] ** 2)
    eb_cum = np.cumsum(h_seg ** 2)
    ea = ea_cum[ov_k - 1]
    eb = eb_cum[ov_k - 1]
    ncc = ck / np.sqrt(np.maximum(ea * eb, 1e-24))

    idx = int(np.argmax(ncc))
    peak = float(ncc[idx])
    best_ov = int(ov_k[idx])

    # Uniqueness against best peak at least 0.5 s away
    far = np.abs(ov_k - best_ov) > int(0.5 * sr)
    second = float(np.max(ncc[far])) if np.any(far) else 0.0
    uniqueness = peak / max(second, 1e-6)

    # Check relative speed drift (e.g. r_ref or RPM mismatch between layers)
    drift_ms = float("nan")
    if best_ov >= int(4.0 * sr):
        half = best_ov // 2
        ta, tb = t_seg[-best_ov:], h_seg[:best_ov]
        max_d = int(0.15 * sr)
        lags_h = []
        for s0, s1 in ((0, half), (half, best_ov)):
            c_h = signal.correlate(ta[s0:s1], tb[s0:s1], mode="full", method="fft")
            l_h = signal.correlation_lags(s1 - s0, s1 - s0, mode="full")
            mk = np.abs(l_h) <= max_d
            lags_h.append(int(l_h[mk][int(np.argmax(c_h[mk]))]))
        drift_ms = (lags_h[1] - lags_h[0]) / sr * 1000.0

    return {
        "found": True,
        "ov_samples": best_ov,
        "ov_sec": best_ov / sr,
        "ncc": peak,
        "second_peak": second,
        "uniqueness": uniqueness,
        "drift_ms": drift_ms,
    }


def _resample_b_to_match_drift(b: np.ndarray, drift_ms: float, ov_sec: float, sr: int) -> np.ndarray:
    """Correct tiny linear speed mismatch (e.g. 0.1-0.5% r_ref error) between layers."""
    if not np.isfinite(drift_ms) or ov_sec < 4.0:
        return b
    # lag is evaluated over centers separated by ov_sec / 2
    ratio = 1.0 + (drift_ms * 1e-3) / (0.5 * ov_sec)
    if abs(ratio - 1.0) > 0.02 or abs(drift_ms) < 0.5:
        return b
    n_out = int(round(len(b) / ratio))
    t_in = np.arange(len(b), dtype=np.float64)
    t_out = np.linspace(0.0, len(b) - 1.0, n_out, dtype=np.float64)
    out = np.column_stack([np.interp(t_out, t_in, b[:, c]) for c in range(b.shape[1])])
    log.info(f"    drift-corrected layer B speed ratio = {ratio:.6f} (drift was {drift_ms:+.2f} ms)")
    return out


def blend_pair(
    a: np.ndarray,
    b: np.ndarray,
    ov: int,
    sr: int,
    mode: str = "xfade",
    match_gain: bool = True,
) -> np.ndarray:
    """Join A and B across ov overlapping samples with gain match + cosine transition."""
    ov_a = a[-ov:]
    ov_b = b[:ov]
    if match_gain:
        rms_a = float(np.sqrt(np.mean(ov_a ** 2)))
        rms_b = float(np.sqrt(np.mean(ov_b ** 2)))
        gain = float(np.clip(rms_a / max(rms_b, 1e-12), 0.5, 2.0))
        b = b * gain
        ov_b = b[:ov]
        log.info(f"    gain match: B *= {gain:.3f}")

    if mode == "average" and ov > int(1.0 * sr):
        # Smooth 0.5 s ramps into/out of a 50/50 average across the overlap (+3 dB noise reduction)
        ramp = min(ov // 3, int(0.5 * sr))
        w = np.full(ov, 0.5, dtype=np.float64)
        t_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ramp)))
        w[:ramp] = 0.5 * t_in
        w[-ramp:] = 0.5 + 0.5 * t_in
    else:
        # Full raised-cosine cross-fade across overlap (best when edge of A is noisier than center of B)
        w = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ov)))

    blended = (1.0 - w[:, None]) * ov_a + w[:, None] * ov_b
    return np.concatenate([a[:-ov], blended, b[ov:]], axis=0)


def join_layers(layers, suffix, *, max_ov_sec=60.0, min_ov_sec=2.0, min_ncc=0.25,
                min_uniq=1.4, mode="xfade", fix_drift=False, gap_sec=None, out=None) -> Path:
    """Align and fuse decoded layer WAVs into one joined track. Fails loudly without overlap."""
    wavs = [config.OUT_DIR / f"{name}_{suffix}.wav" for name in layers]
    for name, wp in zip(layers, wavs):
        if not wp.exists():
            raise PipelineError(f"Missing {wp}; run `vinyl2audio decode <project.toml> --layer {name}` first. "
                                "If decode reported no stereo walls, set [audio] default_output = \"falling\".")

    cur, sr = _load_wav(wavs[0])
    log.info(f"Start: {wavs[0].name} ({len(cur)/sr:.2f} s, {cur.shape[1]} ch, {sr} Hz)")

    for name, wp in zip(layers[1:], wavs[1:]):
        nxt, sr_n = _load_wav(wp)
        if sr_n != sr:
            raise ValueError(f"Sample rate mismatch: {wp} is {sr_n} Hz, expected {sr} Hz")
        if nxt.shape[1] != cur.shape[1]:
            raise ValueError(f"Channel count mismatch: {wp} has {nxt.shape[1]} ch, expected {cur.shape[1]} ch")

        a_hp = _to_mono_hp(cur, sr)
        b_hp = _to_mono_hp(nxt, sr)
        res = find_audio_overlap(a_hp, b_hp, sr, max_ov_sec=max_ov_sec, min_ov_sec=min_ov_sec)
        log.info(
            f"\nJoin -> {wp.name} ({len(nxt)/sr:.2f} s): "
            f"best_ov={res.get('ov_sec', 0.0):.2f} s | ncc={res.get('ncc', 0.0):+.3f} | "
            f"uniq={res.get('uniqueness', 0.0):.2f} | drift={res.get('drift_ms', float('nan')):+.2f} ms"
        )

        ok = res["found"] and res["ncc"] >= min_ncc and res["uniqueness"] >= min_uniq
        if ok:
            ov = int(res["ov_samples"])
            if fix_drift and np.isfinite(res["drift_ms"]) and abs(res["drift_ms"]) >= 0.5:
                nxt = _resample_b_to_match_drift(nxt, res["drift_ms"], res["ov_sec"], sr)
                # Re-lock exact overlap sample after speed correction
                res2 = find_audio_overlap(a_hp, _to_mono_hp(nxt, sr), sr,
                                          max_ov_sec=min(max_ov_sec, res["ov_sec"] + 2.0),
                                          min_ov_sec=max(min_ov_sec, res["ov_sec"] - 2.0))
                ov = int(res2["ov_samples"])
                log.info(f"    post-drift relock: ov={res2['ov_sec']:.2f} s, ncc={res2['ncc']:+.3f}, drift={res2['drift_ms']:+.2f} ms")
            cur = blend_pair(cur, nxt, ov, sr, mode=mode)
            log.info(f"  Merged! Running length = {len(cur)/sr:.2f} s")
        else:
            if gap_sec is None:
                raise PipelineError(
                    f"No confident overlap between previous audio and {name} "
                    f"(ncc={res.get('ncc', 0.0):+.3f}, uniq={res.get('uniqueness', 0.0):.2f}). "
                    "Pass --gap-sec <seconds> (or set [join] gap_sec) to join with silence, or shoot a bridge ring."
                )
            gap = np.zeros((max(0, int(round(gap_sec * sr))), cur.shape[1]), dtype=np.float64)
            log.info(f"  [GAP] Inserting {gap_sec:.2f} s of silence (no confident overlap).")
            cur = np.concatenate([cur, gap, nxt], axis=0)

    cur = norm_peak(cur, peak=0.85)
    out_path = out or (config.OUT_DIR / f"joined_{'_'.join(layers)}_{suffix}.wav")
    sf.write(str(out_path), cur.squeeze(), sr, subtype="PCM_24")
    log.info(f"\nSaved {out_path} ({len(cur)/sr:.2f} s)")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Align and fuse N decoded vinyl layers in 1D audio space.")
    p.add_argument("--project", type=Path, default=None, help="project.toml (default: ./project.toml if present)")
    p.add_argument("--layers", nargs="+", default=None,
                   help="Ordered outer->inner, e.g. --layers outer bridge middle (default: project layers)")
    p.add_argument("--suffix", default=None,
                   help="WAV suffix under output/ (default: project's audio.default_output, else full_falling)")
    p.add_argument("--max-ov-sec", type=float, default=60.0)
    p.add_argument("--min-ov-sec", type=float, default=2.0)
    p.add_argument("--min-ncc", type=float, default=0.25)
    p.add_argument("--min-uniq", type=float, default=1.4)
    p.add_argument("--mode", choices=["xfade", "average"], default="xfade")
    p.add_argument("--fix-drift", action="store_true", help="Resample next layer if overlap speed drift > 0.5 ms")
    p.add_argument("--gap-sec", type=float, default=None,
                   help="If no confident overlap is found, insert this much silence (s) instead of aborting")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    proj_path = default_project_path(args.project)
    project = load_project(proj_path) if proj_path else None
    if project is not None:
        config.RAW_DIR, config.CACHE_DIR, config.DEBUG_DIR, config.OUT_DIR = (
            project.raw_dir, project.cache_dir, project.debug_dir, project.out_dir)
    if args.layers is None:
        args.layers = list(project.layer_names) if project else ["outer", "middle"]
    elif project is not None:
        bad = [n for n in args.layers if n not in project.layer_names]
        if bad:
            p.error(f"--layers must be in {list(project.layer_names)}, got {bad}")
    if args.suffix is None:
        args.suffix = f"full_{project.audio.default_output}" if project else "full_falling"

    return join_layers(
        args.layers, args.suffix, max_ov_sec=args.max_ov_sec, min_ov_sec=args.min_ov_sec,
        min_ncc=args.min_ncc, min_uniq=args.min_uniq, mode=args.mode,
        fix_drift=args.fix_drift, gap_sec=args.gap_sec, out=args.out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
