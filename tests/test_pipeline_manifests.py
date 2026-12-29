"""Phase 4: pipeline manifest skip/invalidation with monkeypatched tiny stages."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from vinyl2audio import pipeline
from vinyl2audio.cli import init_project
from vinyl2audio.io import PipelineError, load_registration_global
from vinyl2audio.registration.tilt import assert_unrectified
from vinyl2audio.settings import load_project


def _project(tmp_path: Path, join_enabled: bool = False):
    (tmp_path / "scan").mkdir(parents=True, exist_ok=True)
    toml = tmp_path / "project.toml"
    toml.write_text(f"""
rpm = 45.0
output_sr = 48000
raw_dir = "scan"
cache_dir = "cache"
debug_dir = "debug"
out_dir = "output"

[[layers]]
name = "outer"
frame_range = [6229, 6271]

[[layers]]
name = "middle"
frame_range = [6272, 6309]

[join]
enabled = {str(join_enabled).lower()}
""")
    (tmp_path / "scan" / "DSC06229.ARW").write_bytes(b"fake-raw")
    (tmp_path / "scan" / "DSC06272.ARW").write_bytes(b"fake-raw")
    return load_project(toml)


def _fake_funcs(calls: list):
    def make(stage, filenames):
        def run(project, layer):
            calls.append((stage, layer))
            cache = project.cache_dir / layer
            cache.mkdir(parents=True, exist_ok=True)
            outs = []
            for fn in filenames:
                p = cache / fn
                p.parent.mkdir(parents=True, exist_ok=True)
                if fn.endswith(".npz"):
                    np.savez(p, x=np.array([1]))
                elif fn.endswith(".npy"):
                    np.save(p, np.zeros((2, 2), dtype=np.float32))
                elif fn.endswith(".json"):
                    p.write_text("{}")
                else:
                    p.write_bytes(b"fake")
                outs.append(p)
            return outs
        return run

    def decode(project, layer):
        calls.append(("decode", layer))
        out = project.out_dir / f"{layer}_full_mono_best.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"fake-wav")
        return [out]

    def join(project):
        calls.append(("join", None))
        out = project.out_dir / "joined_outer_middle_full_mono_best.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"fake-joined")
        return [out]

    return {
        "preprocess": make("preprocess", ["meta.json", "frames/000.npy"]),
        "register": make("register", ["registration.json"]),
        "tilt": make("tilt", ["fitted_geom_fixcy.json"]),
        "refine": make("refine", ["registration_global.json"]),
        "track": make("track", ["full_matrix.npz", "tracking_report.json"]),
        "decode": decode,
        "join": join,
    }


def test_fresh_run_executes_all_then_skips_everything(tmp_path):
    project = _project(tmp_path)
    calls: list = []
    funcs = _fake_funcs(calls)
    pipeline.run_project(project, stage_funcs=funcs)
    assert len(calls) == 12  # 6 stages x 2 layers, join disabled
    calls.clear()
    pipeline.run_project(project, stage_funcs=funcs)
    assert calls == []


def test_setting_change_reruns_only_stage_and_downstream(tmp_path):
    project = _project(tmp_path)
    calls: list = []
    funcs = _fake_funcs(calls)
    pipeline.run_project(project, stage_funcs=funcs)
    calls.clear()
    # audio.declick_k affects only decode
    changed = replace(project, audio=replace(project.audio, declick_k=99.0))
    pipeline.run_project(changed, stage_funcs=funcs)
    assert sorted(calls) == [("decode", "middle"), ("decode", "outer")]
    calls.clear()
    # tracking change reruns track + decode only
    changed2 = replace(changed, tracking=replace(changed.tracking, dp_radius=9))
    pipeline.run_project(changed2, stage_funcs=funcs)
    assert sorted(calls) == [("decode", "middle"), ("decode", "outer"),
                              ("track", "middle"), ("track", "outer")]


def test_deleted_output_triggers_rebuild(tmp_path):
    project = _project(tmp_path)
    calls: list = []
    funcs = _fake_funcs(calls)
    pipeline.run_project(project, stage_funcs=funcs)
    (project.cache_dir / "outer" / "full_matrix.npz").unlink()
    calls.clear()
    pipeline.run_project(project, stage_funcs=funcs)
    assert ("track", "outer") in calls and ("decode", "outer") in calls
    assert ("track", "middle") not in calls


def test_join_runs_when_enabled(tmp_path):
    project = _project(tmp_path, join_enabled=True)
    calls: list = []
    pipeline.run_project(project, stage_funcs=_fake_funcs(calls))
    assert ("join", None) in calls
    calls.clear()
    pipeline.run_project(project, stage_funcs=_fake_funcs(calls))
    assert calls == []


def test_missing_registration_global_raises_no_fallback(tmp_path):
    cache = tmp_path / "cache" / "outer"
    cache.mkdir(parents=True)
    (cache / "registration.json").write_text("{}")
    with pytest.raises(PipelineError, match="refine"):
        load_registration_global(cache, "project.toml")


def test_tilt_rejects_already_rectified_registration():
    assert_unrectified([{"cy": 1.0}, {"cy": 2.0, "g1": 0.0, "g2": 0.0}])  # no raise
    with pytest.raises(PipelineError, match="already tilt-rectified"):
        assert_unrectified([{"cy": 1.0, "g1": 0.01}])


def test_init_writes_loadable_project_and_refuses_overwrite(tmp_path):
    target = init_project(tmp_path)
    project = load_project(target)
    assert project.layer_names == ("outer",)
    with pytest.raises(PipelineError, match="already exists"):
        init_project(tmp_path)
    init_project(tmp_path, force=True)  # overwrite allowed with force
