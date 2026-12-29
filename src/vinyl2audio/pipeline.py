"""Pipeline orchestration: stage order, hash manifests, skip/invalidate logic.

Stages per layer: preprocess -> register -> tilt -> refine -> track -> decode,
then an optional cross-layer join. A stage is skipped only when its manifest
matches the current stage code hash, input hashes, and settings, and every
declared output still exists with a matching checksum. Once a stage reruns,
all downstream stages are forced to rerun. Manifests are only written by
actual executions (``run`` / standalone stage commands) — never synthesized
for pre-existing outputs.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from vinyl2audio import legacy_config as config
from vinyl2audio.io import PipelineError, load_json, save_json
from vinyl2audio.settings import Project

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
STAGES = ("preprocess", "register", "tilt", "refine", "track", "decode")
PACKAGE_DIR = Path(__file__).parent

_STAGE_CODE_FILES: dict[str, list[str]] = {
    "preprocess": ["imaging/preprocess.py", "imaging/raw.py", "imaging/unwrap.py", "io.py"],
    "register": ["registration/polar.py", "registration/features.py", "imaging/unwrap.py", "io.py"],
    "tilt": ["registration/tilt.py", "imaging/unwrap.py", "tracking/edges.py",
             "tracking/seeds.py", "tracking/dp.py", "tracking/_dp_viterbi.c",
             "tracking/constants.py", "dsp_utils.py", "io.py"],
    "refine": ["registration/refine.py", "registration/features.py", "registration/tilt.py",
               "imaging/unwrap.py", "tracking/edges.py", "tracking/seeds.py",
               "tracking/dp.py", "tracking/_dp_viterbi.c", "tracking/constants.py",
               "dsp_utils.py", "io.py"],
    "track": ["tracking/run.py", "tracking/dp.py", "tracking/edges.py", "tracking/fusion.py",
              "tracking/loop.py", "tracking/offpicture.py", "tracking/repair.py",
              "tracking/seeds.py", "tracking/shape.py", "tracking/constants.py",
              "tracking/result.py", "tracking/_dp_viterbi.c", "dsp_utils.py",
              "imaging/unwrap.py", "io.py"],
    "decode": ["audio/decode.py", "audio/declick.py", "audio/denoise.py", "audio/filters.py",
               "audio/splice.py", "audio/stereo.py", "audio/wow.py", "dsp_utils.py", "io.py"],
    "join": ["audio/join.py", "audio/stereo.py", "audio/denoise.py", "io.py"],
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stage_code_hash(stage: str) -> str:
    from vinyl2audio import __version__
    h = hashlib.sha256()
    h.update(f"vinyl2audio {__version__} schema={SCHEMA_VERSION} stage={stage}\n".encode())
    for rel in _STAGE_CODE_FILES[stage]:
        p = PACKAGE_DIR / rel
        h.update(rel.encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def apply_project(project: Project) -> None:
    """Point legacy stage modules (vinyl2audio.legacy_config) at the project."""
    config.RAW_DIR = project.raw_dir
    config.CACHE_DIR = project.cache_dir
    config.DEBUG_DIR = project.debug_dir
    config.OUT_DIR = project.out_dir
    config.USE_CHANNEL = project.preprocess.use_channel
    config.FLATFIELD_SIGMA = project.preprocess.flatfield_sigma
    config.FLATFIELD_CLIP = project.preprocess.flatfield_clip
    config.DEMOSAIC = project.preprocess.demosaic
    config.REG_SCALE = project.registration.reg_scale
    config.SEARCH_RADIUS_FRAC = project.tracking.search_radius_frac
    config.MIN_PEAK_DIST_FRAC = project.tracking.min_peak_dist_frac
    config.RPM = project.rpm
    config.OUTPUT_SR = project.output_sr
    config.HIGHPASS_HZ = project.audio.highpass_hz
    config.LOWPASS_HZ = project.audio.lowpass_hz
    config.DECLICK_K = project.audio.declick_k


def _rel(project: Project, path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(project.root.resolve()))
    except ValueError:
        return str(path)


def _hash_inputs(project: Project, paths: list[Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in paths:
        out[_rel(project, p)] = _sha256_file(p) if p.is_file() else "<missing>"
    return out


def _canonical(obj) -> object:
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


def _layer_inputs(project: Project, stage: str, layer: str) -> list[Path]:
    cache = project.cache_dir / layer
    frames = sorted((cache / "frames").glob("*.npy")) if (cache / "frames").is_dir() else []
    if stage == "preprocess":
        return list(project.layer(layer).discover(project))
    if stage == "register":
        return [cache / "meta.json", *frames]
    if stage == "tilt":
        return [cache / "registration.json"]
    if stage == "refine":
        return [cache / "registration.json", cache / "fitted_geom_fixcy.json"]
    if stage == "track":
        return [cache / "registration_global.json", *frames]
    if stage == "decode":
        return [cache / "full_matrix.npz"]
    raise ValueError(stage)


def _stage_settings(project: Project, stage: str, layer: str) -> dict:
    if stage == "preprocess":
        spec = project.layer(layer)
        return {"preprocess": _canonical(asdict(project.preprocess)),
                "frame_range": list(spec.frame_range) if spec.frame_range else None,
                "photos": spec.photos}
    if stage == "register":
        return {"registration": _canonical(asdict(project.registration))}
    if stage == "tilt":
        return {"stride": 2, "fix_cy": True,
                "search_radius_frac": project.tracking.search_radius_frac}
    if stage == "refine":
        return {"search_radius_frac": project.tracking.search_radius_frac}
    if stage == "track":
        return {"tracking": _canonical(asdict(project.tracking))}
    if stage == "decode":
        return {"audio": _canonical(asdict(project.audio)), "rpm": project.rpm,
                "output_sr": project.output_sr}
    if stage == "join":
        return {"join": _canonical(asdict(project.join)),
                "default_output": project.audio.default_output,
                "layers": list(project.layer_names)}
    raise ValueError(stage)


def _manifest_path(project: Project, stage: str, layer: str | None) -> Path:
    if stage == "join":
        return project.cache_dir / "manifests" / "join.json"
    return project.cache_dir / layer / "manifests" / f"{stage}.json"  # type: ignore[operator]


def _manifest_fresh(project: Project, stage: str, layer: str | None,
                    code_hash: str, inputs: dict[str, str], settings: dict) -> bool:
    mp = _manifest_path(project, stage, layer)
    if not mp.is_file():
        return False
    try:
        m = load_json(mp)
    except Exception:
        return False
    if m.get("schema_version") != SCHEMA_VERSION or m.get("stage_code_hash") != code_hash:
        return False
    if m.get("inputs") != inputs or m.get("settings") != settings:
        return False
    outputs = m.get("outputs") or {}
    if not outputs:
        return False
    for rel, sha in outputs.items():
        p = Path(rel) if Path(rel).is_absolute() else project.root / rel
        if not p.is_file() or _sha256_file(p) != sha:
            return False
    return True


def _write_manifest(project: Project, stage: str, layer: str | None,
                    code_hash: str, inputs: dict[str, str], settings: dict,
                    outputs: list[Path]) -> None:
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "stage": stage,
        "layer": layer,
        "stage_code_hash": code_hash,
        "inputs": inputs,
        "settings": settings,
        "outputs": {_rel(project, p): _sha256_file(p) for p in outputs if p.is_file()},
    }
    save_json(_manifest_path(project, stage, layer), manifest)


# --- default stage implementations -------------------------------------------

def _stage_preprocess(project: Project, layer: str) -> list[Path]:
    from vinyl2audio.imaging import preprocess
    spec = project.layer(layer)
    arws = spec.discover(project)
    if not arws:
        raise PipelineError(
            f"No photos for layer '{layer}' in {project.raw_dir}; "
            "check frame_range / photos in the project file.")
    lo, hi = spec.frame_range if spec.frame_range else (0, 0)
    preprocess.preprocess_layer(layer, lo, hi, force=True, arws=arws)
    cache = project.cache_dir / layer
    return [cache / "meta.json", *sorted((cache / "frames").glob("*.npy"))]


def _stage_register(project: Project, layer: str) -> list[Path]:
    from vinyl2audio.registration import polar
    polar.register_layer(layer, project=project)
    return [project.cache_dir / layer / "registration.json"]


def _stage_tilt(project: Project, layer: str) -> list[Path]:
    from vinyl2audio.registration import tilt
    geom = project.cache_dir / layer / "fitted_geom_fixcy.json"
    tilt.fit_tilt(layer, stride=2, fix_cy=True, save_geom=geom, project=project)
    return [geom]


def _stage_refine(project: Project, layer: str) -> list[Path]:
    from vinyl2audio.registration import refine
    geom = project.cache_dir / layer / "fitted_geom_fixcy.json"
    if not geom.is_file():
        raise PipelineError(
            f"Missing {geom}; run `vinyl2audio tilt {project.root / 'project.toml'}` first.")
    out = refine.refine_layer(layer, geom, save=True, project=project)
    return [out] if out else []


def _tracking_kwargs(project: Project) -> dict:
    t = project.tracking
    return {
        "rise_cap": t.rise_cap, "rise_track_r": t.rise_track_r, "pred_alpha": t.pred_alpha,
        "close_w": t.close_w, "fall_prep": t.fall_prep, "dp_radius": t.dp_radius,
        "readout": t.readout, "rise_prep": t.rise_prep, "hh_frac": t.hh_frac,
        "conflict_px": t.conflict_px, "width_fault_px": t.width_fault_px,
        "width_step_px": t.width_step_px, "edge_step_min": t.edge_step_min,
        "half_sep": t.default_half_sep, "shape_half_widths": t.shape_half_widths,
        "shape_weight": t.shape_weight, "wall_width": t.wall_width,
        "fall_wide_r": t.fall_wide_r, "rise_snap_r": t.rise_snap_r,
        "search_radius_frac": t.search_radius_frac,
        "min_peak_dist_frac": t.min_peak_dist_frac,
        "project": project,
    }


def _stage_track(project: Project, layer: str) -> list[Path]:
    from vinyl2audio.tracking.run import run_tracking
    npz = run_tracking(layer, **_tracking_kwargs(project))
    cache = project.cache_dir / layer
    return [p for p in (npz, cache / "tracking_report.json") if p.is_file()]


def _stage_decode(project: Project, layer: str) -> list[Path]:
    from vinyl2audio.audio.decode import decode_full
    a = project.audio
    args = SimpleNamespace(
        rpm=project.rpm, reverse=a.reverse, highpass=a.highpass_hz, lowpass=a.lowpass_hz,
        declick_k=a.declick_k, decrackle_k=a.effective_decrackle_k, no_declick=False,
        denoise_db=a.denoise_db, noise_profile=None, side_highpass=a.side_highpass_hz,
        declick_near_k=a.declick_near_k, declick_near_ms=a.declick_near_ms,
        playback_eq_us=a.playback_eq_us, correct_wow=a.correct_wow,
    )
    decode_full(layer, args, project=project)
    return sorted(project.out_dir.glob(f"{layer}_full_*.wav"))


def _stage_join(project: Project) -> list[Path]:
    from vinyl2audio.audio.join import join_layers
    j = project.join
    out = join_layers(
        list(project.layer_names), f"full_{project.audio.default_output}",
        max_ov_sec=j.max_ov_sec, min_ov_sec=j.min_ov_sec, min_ncc=j.min_ncc,
        min_uniq=j.min_uniq, mode=j.mode, fix_drift=j.fix_drift, gap_sec=j.gap_sec)
    return [out]


DEFAULT_STAGE_FUNCS = {
    "preprocess": _stage_preprocess,
    "register": _stage_register,
    "tilt": _stage_tilt,
    "refine": _stage_refine,
    "track": _stage_track,
    "decode": _stage_decode,
    "join": _stage_join,
}


def _join_inputs(project: Project) -> list[Path]:
    suffix = f"full_{project.audio.default_output}"
    return [project.out_dir / f"{name}_{suffix}.wav" for name in project.layer_names]


def _execute_stage(project: Project, stage: str, layer: str | None,
                   funcs: dict, force_downstream: bool) -> bool:
    """Execute one stage (with skip check). Returns True if it actually ran."""
    apply_project(project)
    code_hash = _stage_code_hash(stage)
    inputs = _hash_inputs(project, _join_inputs(project) if stage == "join"
                           else _layer_inputs(project, stage, layer))  # type: ignore[arg-type]
    settings = _stage_settings(project, stage, layer or "")
    label = stage if layer is None else f"{stage} [{layer}]"
    if not force_downstream and _manifest_fresh(project, stage, layer, code_hash, inputs, settings):
        log.info("skip %s (manifest fresh)", label)
        return False
    t0 = time.monotonic()
    log.info("run %s ...", label)
    outputs = funcs[stage](project) if stage == "join" else funcs[stage](project, layer)
    _write_manifest(project, stage, layer, code_hash, inputs, settings, list(outputs))
    log.info("done %s in %.1fs -> %d outputs", label, time.monotonic() - t0, len(list(outputs)))
    return True


def run_single_stage(project: Project, stage: str, layer: str | None = None,
                     stage_funcs: dict | None = None) -> list[Path]:
    """Run one stage directly (standalone CLI commands; no skip check)."""
    funcs = {**DEFAULT_STAGE_FUNCS, **(stage_funcs or {})}
    if stage == "join":
        _execute_stage(project, stage, None, funcs, force_downstream=True)
        return [project.out_dir / f"joined_{'_'.join(project.layer_names)}_full_{project.audio.default_output}.wav"]
    apply_project(project)
    code_hash = _stage_code_hash(stage)
    inputs = _hash_inputs(project, _layer_inputs(project, stage, layer))  # type: ignore[arg-type]
    settings = _stage_settings(project, stage, layer or "")
    outputs = funcs[stage](project, layer)
    _write_manifest(project, stage, layer, code_hash, inputs, settings, list(outputs))
    return list(outputs)


def run_project(project: Project, layers: list[str] | None = None,
                from_stage: str | None = None, force: bool = False,
                stage_funcs: dict | None = None) -> None:
    """Run the full pipeline with manifest-based skipping/invalidation."""
    funcs = {**DEFAULT_STAGE_FUNCS, **(stage_funcs or {})}
    targets = list(layers) if layers else list(project.layer_names)
    for name in targets:
        try:
            project.layer(name)  # validates
        except ValueError as e:
            raise PipelineError(str(e)) from e
    start = STAGES.index(from_stage) if from_stage else 0
    base_forced = force or from_stage is not None
    join_forced = base_forced
    for layer in targets:
        # Invalidation is per-layer: a rerun in one layer's chain forces only
        # that layer's downstream stages (join is forced if any layer reran).
        downstream = base_forced
        for stage in STAGES[start:]:
            ran = _execute_stage(project, stage, layer, funcs, downstream)
            if ran:
                downstream = True
                join_forced = True
    if len(targets) > 1 and project.join.enabled:
        _execute_stage(project, "join", None, funcs, join_forced)
    elif len(targets) > 1:
        log.info("skip join (join.enabled = false in project.toml)")
