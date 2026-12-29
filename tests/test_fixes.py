import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import vinyl2audio
from vinyl2audio import cli, pipeline
from vinyl2audio.audio.decode import decode_full
from vinyl2audio.settings import load_project

BASE = '[[layers]]\nname = "outer"\nframe_range = [1, 2]\n'


def _project(tmp_path, extra=""):
    path = tmp_path / "project.toml"
    path.write_text(BASE + extra)
    return path


@pytest.mark.parametrize("toml", [
    BASE + "[audoi]\ndeclick_k = 12\n",           # misspelled section
    'raw_dri = "x"\n' + BASE,                      # misspelled top-level key
    BASE + '[tracking]\nreadout = "half_height"\n',  # used to run as blend_shape
])
def test_bad_project_file_is_rejected(tmp_path, toml):
    path = tmp_path / "project.toml"
    path.write_text(toml)
    with pytest.raises(ValueError):
        load_project(path)


@pytest.mark.parametrize("text", ["rpm = \n", None])
def test_cli_reports_bad_project_without_traceback(tmp_path, capsys, text):
    path = tmp_path / "project.toml"
    if text is not None:
        path.write_text(text)
    assert cli.main(["check", str(path)]) == 1
    assert capsys.readouterr().err.startswith("error:")


def test_manifests_watch_every_tracking_dependency():
    root = Path(vinyl2audio.__file__).parent

    def imports(rel, seen):
        if rel in seen:
            return
        seen.add(rel)
        for node in ast.walk(ast.parse((root / rel).read_text())):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("vinyl2audio"):
                for mod in [node.module] + [f"{node.module}.{a.name}" for a in node.names]:
                    target = "/".join(mod.split(".")[1:]) + ".py"
                    if (root / target).is_file():
                        imports(target, seen)

    for stage, main in (("tilt", "registration/tilt.py"), ("refine", "registration/refine.py"),
                        ("track", "tracking/run.py")):
        seen = set()
        imports(main, seen)
        needed = {f for f in seen if f.startswith("tracking/")}
        assert needed <= set(pipeline._STAGE_CODE_FILES[stage]), stage


def test_mono_only_decode_removes_earlier_wavs(tmp_path):
    project = load_project(_project(tmp_path))
    cache = project.cache_dir / "outer"
    cache.mkdir(parents=True)
    n = 20_000
    wall = 100.0 + np.sin(np.arange(n) / 7.0)[None, :]
    zero = {f"{k}_{s}": np.array([0]) for k in ("dk", "a", "b", "ov_mid") for s in "fr"}
    np.savez(cache / "full_matrix.npz", mat_rise=wall, mat_fall=wall,
             rev_len=np.array([n]), rise_ok=np.array([False]), **zero)
    project.out_dir.mkdir()
    stale = project.out_dir / "outer_full_mono_best.wav"
    stale.write_bytes(b"old")
    args = SimpleNamespace(rpm=45.0, reverse=True, highpass=40.0, lowpass=5500.0, declick_k=12.0,
                           decrackle_k=None, no_declick=False, denoise_db=9.0,
                           noise_profile=None, side_highpass=150.0)
    decode_full("outer", args, project=project)
    assert not stale.exists()
    assert (project.out_dir / "outer_full_falling.wav").exists()
