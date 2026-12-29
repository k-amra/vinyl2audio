from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path
from unittest.mock import patch

import vinyl2audio
from vinyl2audio import cli, pipeline
from vinyl2audio.settings import LayerSpec, Project


def test_all_package_modules_import() -> None:
    names = [m.name for m in pkgutil.walk_packages(vinyl2audio.__path__, prefix="vinyl2audio.")]
    assert "vinyl2audio.viz.disc" in names
    assert "vinyl2audio.viz.dashboard" in names
    for name in names:
        importlib.import_module(name)


def test_cli_verbose_before_and_after_subcommand() -> None:
    p = cli.build_parser()
    assert bool(getattr(p.parse_args(["run", "project.toml"]), "verbose", False)) is False
    assert bool(getattr(p.parse_args(["--verbose", "run", "project.toml"]), "verbose", False)) is True
    assert bool(getattr(p.parse_args(["run", "project.toml", "--verbose"]), "verbose", False)) is True
    assert bool(getattr(p.parse_args(["decode", "project.toml", "--verbose"]), "verbose", False)) is True


def test_layer_discover_case_insensitive_flat_and_subdir(tmp_path: Path) -> None:
    raw = tmp_path / "scan"
    (raw / "outer" / "nested").mkdir(parents=True)
    flat_a = raw / "DSC0001.arw"
    flat_b = raw / "dsc0002.ARW"
    sub_a = raw / "outer" / "dsc0003.arw"
    nested = raw / "outer" / "nested" / "dsc0004.arw"
    for f in (flat_a, flat_b, sub_a, nested):
        f.write_bytes(b"")

    proj = Project(
        root=tmp_path,
        raw_dir=raw,
        cache_dir=tmp_path / "cache",
        debug_dir=tmp_path / "debug",
        out_dir=tmp_path / "output",
        layers=(
            LayerSpec(name="flat", photos="*.ARW"),
            LayerSpec(name="sub", photos="outer/*.ARW"),
        ),
    )
    assert proj.layer("flat").discover(proj) == [flat_a, flat_b]
    assert proj.layer("sub").discover(proj) == [sub_a]


def test_stage_preprocess_passes_force_true(tmp_path: Path) -> None:
    raw = tmp_path / "scan"
    raw.mkdir()
    (raw / "DSC0001.ARW").write_bytes(b"")
    proj = Project(
        root=tmp_path,
        raw_dir=raw,
        cache_dir=tmp_path / "cache",
        debug_dir=tmp_path / "debug",
        out_dir=tmp_path / "output",
        layers=(LayerSpec(name="outer", photos="*.ARW"),),
    )
    with patch("vinyl2audio.imaging.preprocess.preprocess_layer") as mock_pre:
        pipeline._stage_preprocess(proj, "outer")
    mock_pre.assert_called_once()
    assert mock_pre.call_args.kwargs.get("force") is True
