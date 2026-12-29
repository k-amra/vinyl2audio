"""vinyl2audio command-line interface.

Commands:
  vinyl2audio init <dir> [--force]
  vinyl2audio run <project.toml> [--layer NAME] [--from STAGE] [--force] [--no-report] [--verbose]
  vinyl2audio preprocess|register|tilt|refine|track|decode|join <project.toml> [--layer NAME] [--verbose]
  vinyl2audio check <project.toml> [--fast]
  vinyl2audio report <project.toml>
  vinyl2audio nn-denoise <project.toml> --model DIR [--layer NAME] [--input WAV] [--reduce-db N]
  vinyl2audio match-eq <project.toml> --reference FILE [--layer NAME] [--input WAV] [--max-db N]
  vinyl2audio view <project.toml> [--disc]

PipelineError is reported cleanly (no traceback unless --verbose) with exit 1.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # avoid Tk/Tcl crashes under worker threads

from vinyl2audio import pipeline
from vinyl2audio.io import PipelineError
from vinyl2audio.settings import load_project

log = logging.getLogger(__name__)

_STARTER_TOML = '''# vinyl2audio project — edit layer frame ranges / photo globs for your record.
rpm = 45.0
output_sr = 48000
raw_dir = "scan"
cache_dir = "cache"
debug_dir = "debug"
out_dir = "output"

# Add one [[layers]] block per ring of photos (frame_range for flat DSC*.ARW, or photos glob).
[[layers]]
name = "outer"
frame_range = [1, 40]
# photos = "outer/*.ARW"

# [[layers]]
# name = "middle"
# frame_range = [41, 80]

[preprocess]
use_channel = "green"
flatfield_sigma = 140.0
demosaic = "ahd"

[registration]
reg_scale = 0.25

[tracking]
search_radius_frac = 0.45
min_peak_dist_frac = 0.45
rise_cap = 0.6
rise_prep = "cap"
fall_prep = "sqrt"
readout = "blend_shape"
hh_frac = 0.30
wall_width = 11.0
rise_snap_r = 5
rise_track_r = 3
width_fault_px = 3.5
width_step_px = 1.5
shape_half_widths = [3, 6, 10]
shape_weight = 0.5
edge_step_min = 0.35
conflict_px = 5.0
fall_wide_r = 12
default_half_sep = 6
close_w = 1
dp_radius = 7
pred_alpha = 0.20

[audio]
reverse = true
highpass_hz = 40.0
lowpass_hz = 5500.0
declick_k = 8.0
denoise_db = 9.0
side_highpass_hz = 150.0
default_output = "mono_best"
# Optional, see docs/audio_options.md:
# declick_near_k = 4.0      # declick harder within 2 ms of detected damage
# correct_wow = true        # re-time for an off-centre groove
# playback_eq_us = [3180.0, 318.0, 75.0]   # RIAA

# Set enabled = false when layers do not overlap (no bridge ring shot).
[join]
enabled = true
'''


def init_project(directory: str | Path, force: bool = False) -> Path:
    """Write a starter project.toml in directory (refuses overwrite without force)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    target = d / "project.toml"
    if target.exists() and not force:
        raise PipelineError(f"{target} already exists; pass --force to overwrite.")
    target.write_text(_STARTER_TOML)
    return target


def _check_project(project, fast: bool = False) -> int:
    from vinyl2audio.qa.check import layer_artifacts, layer_qa

    pipeline.apply_project(project)
    ok = True
    for layer in project.layer_names:
        for stage, path in layer_artifacts(project, layer):
            found = path.is_file()
            ok = ok and found
            print(f"[{layer}] {stage:<10} {'OK     ' if found else 'MISSING'} {path}")
        if not fast:
            checks, _ = layer_qa(project, layer)
            for chk in checks:
                print(f"[{layer}] QA {chk['name']:<24} {chk['status']:<4} {chk['value']} ({chk['detail']})")
                ok = ok and chk["status"] == "PASS"
    print("check:", "OK" if ok else "WARN/FAILED (see above)")
    return 0 if ok else 1


def _write_report(project) -> Path:
    from vinyl2audio.viz.report import build_report

    pipeline.apply_project(project)
    path = build_report(project)
    print(f"Report: {path}")
    return path


def _nn_denoise(project, model: str | None, layer: str | None, inputs: list[str] | None,
                reduce_db: float | None) -> int:
    from vinyl2audio.audio import nn_denoise

    if inputs:
        sources = [Path(p) for p in inputs]
    else:
        if layer:
            project.layer(layer)  # a clear error for a mistyped name
        names = [layer] if layer else project.layer_names
        sources = [project.out_dir / f"{name}_full_mono_best_nodenoise.wav" for name in names]
    missing = [str(p) for p in sources if not p.is_file()]
    if missing:
        raise PipelineError(f"no such audio: {', '.join(missing)} (run decode first, or name a file with --input)")
    model = model or os.environ.get("VINYL2AUDIO_NN_MODEL")
    if not model:
        raise PipelineError("pass --model DIR or set VINYL2AUDIO_NN_MODEL (see docs/nn_denoise.md)")
    for path in nn_denoise.denoise_files(sources, nn_denoise.load_net(model), reduce_db):
        print(f"Wrote {path}")
    return 0


def _match_eq(project, reference: str, layer: str | None, inputs: list[str] | None, max_db: float) -> int:
    from vinyl2audio.audio import match_eq

    if inputs:
        sources = [Path(p) for p in inputs]
    else:
        if layer:
            project.layer(layer)  # a clear error for a mistyped name
        names = [layer] if layer else project.layer_names
        sources = [project.out_dir / f"{name}_full_{project.audio.default_output}.wav" for name in names]
    missing = [str(p) for p in [*sources, Path(reference)] if not p.is_file()]
    if missing:
        raise PipelineError(f"no such audio: {', '.join(missing)}")
    # stay inside the band the decoder keeps, or the curve would only lift filtered-away noise
    low, high = max(60.0, 1.5 * project.audio.highpass_hz), 0.9 * project.audio.lowpass_hz
    for path in match_eq.match_files(sources, Path(reference), low, high, max_db):
        print(f"Wrote {path}")
    return 0


def _view_project(project, disc: bool) -> int:
    pipeline.apply_project(project)
    found = sorted(project.debug_dir.rglob("*.png")) if project.debug_dir.is_dir() else []
    for p in found:
        print(p)
    if not found:
        print(f"No debug images under {project.debug_dir} (run tracking first).")
    if disc:
        mosaics = sorted(project.out_dir.glob("*disc*.png")) if project.out_dir.is_dir() else []
        for p in mosaics:
            print(p)
        if not mosaics:
            print(f"No disc mosaics under {project.out_dir}; render with viz.disc (build_mosaic/combine).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--verbose", action="store_true", default=argparse.SUPPRESS,
                        help="DEBUG logging (with traceback on errors)")

    p = argparse.ArgumentParser(prog="vinyl2audio", description=__doc__)
    p.add_argument("--verbose", action="store_true", default=False,
                   help="DEBUG logging (with traceback on errors)")
    sub = p.add_subparsers(dest="command", required=True)

    pi = sub.add_parser("init", parents=[common], help="write a starter project.toml")
    pi.add_argument("directory")
    pi.add_argument("--force", action="store_true")

    pr = sub.add_parser("run", parents=[common], help="run the full pipeline (manifest-skipping)")
    pr.add_argument("project")
    pr.add_argument("--layer", default=None, help="single layer (default: all layers)")
    pr.add_argument("--from", dest="from_stage", default=None, choices=list(pipeline.STAGES))
    pr.add_argument("--force", action="store_true", help="rerun everything from the first stage")
    pr.add_argument("--no-report", action="store_true", help="do not write output/report.html")

    for stage in (*pipeline.STAGES, "join"):
        ps = sub.add_parser(stage, parents=[common], help=f"run only the {stage} stage")
        ps.add_argument("project")
        if stage != "join":
            ps.add_argument("--layer", default=None)

    pc = sub.add_parser("check", parents=[common], help="verify stage artifacts exist")
    pc.add_argument("project")
    pc.add_argument("--fast", action="store_true", help="only check artifact existence (skip QA thresholds)")

    ph = sub.add_parser("report", parents=[common], help="write output/report.html (audio, checks, overlays)")
    ph.add_argument("project")

    pn = sub.add_parser("nn-denoise", parents=[common], help="neural denoiser (optional, needs TensorFlow)")
    pn.add_argument("project")
    pn.add_argument("--model", default=None, help="checkout of denoising-historical-recordings with weights")
    pn.add_argument("--layer", default=None)
    pn.add_argument("--input", action="append", help="denoise this WAV instead (repeatable)")
    pn.add_argument("--reduce-db", type=float, default=None,
                    help="keep the removed part at -N dB instead of dropping it")

    pm = sub.add_parser("match-eq", parents=[common], help="match the tone to a reference release")
    pm.add_argument("project")
    pm.add_argument("--reference", required=True, help="audio file of the same music from a good release")
    pm.add_argument("--layer", default=None)
    pm.add_argument("--input", action="append", help="equalise this WAV instead (repeatable)")
    pm.add_argument("--max-db", type=float, default=9.0, help="largest boost or cut")

    pv = sub.add_parser("view", parents=[common], help="list debug overlays/dashboard images")
    pv.add_argument("project")
    pv.add_argument("--disc", action="store_true", help="also list disc mosaic renders")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    verbose = bool(getattr(args, "verbose", False))
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        if args.command == "init":
            path = init_project(args.directory, force=args.force)
            print(f"Wrote {path}")
            return 0
        project = load_project(args.project)
        if args.command == "run":
            layers = [args.layer] if args.layer else None
            pipeline.run_project(project, layers=layers, from_stage=args.from_stage, force=args.force)
            if not args.no_report:
                try:
                    _write_report(project)
                except Exception as e:  # the audio is done; a broken report must not fail the run
                    if verbose:
                        raise
                    log.warning("report not written: %s", e)
            return 0
        if args.command == "report":
            _write_report(project)
            return 0
        if args.command == "nn-denoise":
            return _nn_denoise(project, args.model, args.layer, args.input, args.reduce_db)
        if args.command == "match-eq":
            return _match_eq(project, args.reference, args.layer, args.input, args.max_db)
        if args.command == "check":
            return _check_project(project, fast=args.fast)
        if args.command == "view":
            return _view_project(project, disc=args.disc)
        # standalone stage commands
        if args.command == "join":
            pipeline.run_single_stage(project, "join")
        else:
            targets = [args.layer] if args.layer else list(project.layer_names)
            for layer in targets:
                try:
                    project.layer(layer)
                except ValueError as e:
                    raise PipelineError(str(e)) from e
            for layer in targets:
                pipeline.run_single_stage(project, args.command, layer)
        return 0
    except (RuntimeError, ValueError, OSError) as e:  # includes PipelineError and bad TOML
        if verbose:
            raise
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
