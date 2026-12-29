"""Phase 2: typed settings parity, discovery, and path resolution."""
from __future__ import annotations

from pathlib import Path

import pytest

from vinyl2audio import legacy_config as config
from vinyl2audio.tracking import constants as td
from vinyl2audio.settings import (
    AudioSettings,
    PreprocessSettings,
    TrackingSettings,
    load_project,
    resolve_npy_path,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_code_defaults_match_config_and_track_constants():
    pp = PreprocessSettings()
    assert (pp.use_channel, pp.flatfield_sigma, pp.demosaic, pp.flatfield_clip) == (
        config.USE_CHANNEL, config.FLATFIELD_SIGMA, config.DEMOSAIC, config.FLATFIELD_CLIP)

    tr = TrackingSettings()
    assert tr.search_radius_frac == config.SEARCH_RADIUS_FRAC
    assert tr.min_peak_dist_frac == config.MIN_PEAK_DIST_FRAC
    assert tr.rise_cap == td.RISE_CAP
    assert tr.wall_width == td.WALL_WIDTH
    assert tr.rise_snap_r == td.RISE_SNAP_R
    assert tr.rise_track_r == td.RISE_TRACK_R
    assert tr.width_fault_px == td.WIDTH_FAULT_PX
    assert tr.width_step_px == td.WIDTH_STEP_PX
    assert tr.shape_half_widths == td.SHAPE_HALF_WIDTHS
    assert tr.shape_weight == td.SHAPE_WEIGHT
    assert tr.edge_step_min == td.EDGE_STEP_MIN
    assert tr.conflict_px == td.CONFLICT_PX
    assert tr.fall_wide_r == td.FALL_WIDE_R
    assert tr.default_half_sep == td.DEFAULT_HALF_SEP
    assert tr.close_w == td.CLOSE_W

    au = AudioSettings()
    assert au.declick_k == config.DECLICK_K == 8.0
    assert au.decrackle_k is None
    assert au.effective_decrackle_k == pytest.approx(5.6)
    assert au.highpass_hz == config.HIGHPASS_HZ
    assert au.lowpass_hz == config.LOWPASS_HZ
    assert au.reverse is True


def test_repo_project_toml_matches_actual_runs():
    proj = load_project(REPO_ROOT / "project.toml")
    assert proj.layer_names == ("outer", "middle")
    assert proj.layer("outer").frame_range == (6229, 6271)
    assert proj.layer("middle").frame_range == (6272, 6309)
    assert proj.rpm == 45.0 and proj.output_sr == 48000
    # Per-project override only: code default above stays 8.0 / derived 5.6.
    assert proj.audio.declick_k == 12.0
    assert proj.audio.decrackle_k == 8.4
    assert proj.audio.effective_decrackle_k == 8.4
    assert proj.preprocess.flatfield_clip is None


def _write_project(root: Path, body: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    p = root / "project.toml"
    p.write_text(body)
    return p


def test_frame_range_and_glob_discovery(tmp_path):
    scan = tmp_path / "scan"
    scan.mkdir()
    for name in ("DSC06229.ARW", "DSC06230.arw", "DSC06272.ARW", "DSC06229.ARW.xmp", "notes.txt"):
        (scan / name).touch()
    proj = load_project(_write_project(tmp_path, """
        [[layers]]
        name = "outer"
        frame_range = [6229, 6271]
        [[layers]]
        name = "globbed"
        photos = "*.ARW"
        """))
    assert [p.name for p in proj.layer("outer").discover(proj)] == ["DSC06229.ARW", "DSC06230.arw"]
    assert [p.name for p in proj.layer("globbed").discover(proj)] == ["DSC06229.ARW", "DSC06230.arw", "DSC06272.ARW"]


def test_dirs_and_npy_resolve_relative_to_project_not_cwd(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    frame = root / "cache" / "outer" / "frames" / "000_DSC06229.npy"
    frame.parent.mkdir(parents=True)
    frame.touch()
    proj = load_project(_write_project(root, """
        raw_dir = "scan"
        cache_dir = "cache"
        [[layers]]
        name = "outer"
        frame_range = [6229, 6271]
        """))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert proj.cache_dir == root / "cache"
    assert proj.raw_dir == root / "scan"
    assert resolve_npy_path("cache/outer/frames/000_DSC06229.npy", proj) == frame
    assert resolve_npy_path(str(frame), proj) == frame


def test_missing_and_invalid_layer_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_project(tmp_path / "nope.toml")
    with pytest.raises(ValueError, match="at least one"):
        load_project(_write_project(tmp_path, 'rpm = 45.0\n'))
    with pytest.raises(ValueError, match="exactly one"):
        load_project(_write_project(tmp_path / "a", """
            [[layers]]
            name = "x"
            frame_range = [1, 2]
            photos = "*.ARW"
            """))
    with pytest.raises(ValueError, match="duplicate"):
        load_project(_write_project(tmp_path / "b", """
            [[layers]]
            name = "x"
            frame_range = [1, 2]
            [[layers]]
            name = "x"
            frame_range = [3, 4]
            """))
    proj = load_project(_write_project(tmp_path / "c", """
        [[layers]]
        name = "outer"
        frame_range = [6229, 6271]
        """))
    with pytest.raises(ValueError, match="unknown layer"):
        proj.layer("middle")
