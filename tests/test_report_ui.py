"""The turntable data and the extra figures in the report."""
import base64
import importlib.util
import json
import os
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from PIL import Image

from vinyl2audio import pipeline
from vinyl2audio.settings import load_project
from vinyl2audio.viz import stats
from vinyl2audio.viz.report import build_report

SR = 48_000
PROJECT = ('[[layers]]\nname = "outer"\nframe_range = [1, 2]\n'
           '[[layers]]\nname = "middle"\nframe_range = [3, 4]\n')
PITCH = 200.0  # large, so that a wrong angle shows up as a wrong radius
# per layer: centre distance, and a bright mark at (column, row) of its only unwrapped frame
LAYERS = {"outer": {"cx": -2000.0, "mark": (400, 300)}, "middle": {"cx": -1400.0, "mark": (150, 560)}}
TX, TY, W, H = 30.0, 5000.0, 600, 800


def _make_layer(project, name, cx, mark):
    """One raw frame holding a mark, its registration, and a 3-turn groove through the mark."""
    cy, r_min, r_max = H / 2, -cx + 10, -cx + W - 10
    r_ref = (r_min + r_max) / 2
    rev = 2 * np.pi * r_ref
    r = r_min + mark[0]
    t = -np.arctan2(H * 0.52, r_ref) + mark[1] / r_ref
    rot = np.ones((H, W), np.float32)
    cv2.circle(rot, (int(round(cx + np.cos(t) * r)), int(round(cy + np.sin(t) * r))), 9, 12.0, -1)

    cache = project.cache_dir / name
    cache.mkdir(parents=True)
    np.save(cache / "frame.npy", np.rot90(rot, k=-1))
    frame = {"name": "f0", "npy": str(cache / "frame.npy"), "cx": cx, "cy": cy, "r_min": r_min,
             "r_max": r_max, "r_ref": r_ref, "tx": TX, "ty": TY}
    (cache / "registration_global.json").write_text(json.dumps({
        "mode": "polar_raw90", "frames": [frame], "r_min": r_min, "r_max": r_max,
        "loop_closure": {"rev_length_px": rev}}))

    rev_len = int(round(rev))
    rows = np.arange(rev_len + 6000)
    x_mark, y_mark = TX + mark[0], TY + mark[1]
    mat = np.stack([x_mark + (g - 1) * PITCH + PITCH * (rows - y_mark) / rev_len for g in range(3)])
    np.savez(cache / "full_matrix.npz", mat_fall=mat, mat_rise=mat + 12, rev_len=[rev_len], rise_ok=[True],
             dk_f=[1], a_f=[0.0], b_f=[0.0], ov_mid_f=[rev_len + 100])
    return mat, rev_len


def _project(tmp_path):
    (tmp_path / "project.toml").write_text(PROJECT)
    project = load_project(tmp_path / "project.toml")
    mats = {name: _make_layer(project, name, **spec) for name, spec in LAYERS.items()}
    project.out_dir.mkdir()
    pipeline.apply_project(project)
    return project, mats


def _tone(path, amplitude=0.5, hz=1000.0, seconds=3.0):
    t = np.arange(int(SR * seconds)) / SR
    sf.write(path, amplitude * np.sin(2 * np.pi * hz * t), SR, subtype="PCM_24")


def _data(page):
    return json.loads(page.split("id='needle-data'>")[1].split("</script>")[0])


def test_levels_and_spectrum_of_a_tone(tmp_path):
    _tone(tmp_path / "tone.wav")
    result = stats.analyse(tmp_path / "tone.wav")
    assert abs(result["peak_db"] + 6.02) < 0.05
    assert abs(result["rms_db"] + 9.03) < 0.05
    assert result["range_db"] < 0.1
    loudest = 31.5 * 2 ** (int(np.argmax(result["bands"])) / 12)
    assert abs(loudest - 1000) < 60


def test_waveform_for_the_page_has_the_right_length_and_shape(tmp_path):
    _tone(tmp_path / "tone.wav", amplitude=0.1, hz=100.0)
    wave = stats.scope_data(tmp_path / "tone.wav")
    values = np.frombuffer(base64.b64decode(wave["data"]), np.int8)
    assert len(values) == 3 * stats.SCOPE_RATE
    assert np.abs(values).max() == 127  # scaled to its own peak
    crossings = np.sum(np.diff(np.signbit(values[2000:6000])) != 0)
    assert abs(crossings - 200) <= 2  # 100 Hz for one second


def test_turntable_data_and_information_sections(tmp_path):
    project, _ = _project(tmp_path)
    for name in ("outer", "middle"):
        for version in ("falling", "mono_best", "mono_best_nodenoise"):
            _tone(project.out_dir / f"{name}_full_{version}.wav")
    _tone(project.out_dir / "joined_outer_middle_full_mono_best.wav", seconds=5.0)

    page = build_report(project).read_text()
    data = _data(page)
    assert list(data["sources"]) == ["joined", "outer", "middle"]  # the whole record is offered first
    assert [v["name"] for v in data["versions"]["outer"]] == ["mono_best", "falling", "mono_best_nodenoise"]
    assert data["versions"]["joined"] == [{"name": "mono_best", "url": "joined_outer_middle_full_mono_best.wav"}]
    assert set(data["scope"]) == {"outer", "middle"}
    for track in data["tracks"].values():  # what the page script reads from viz.needle
        assert {"t", "r", "turn", "period", "dir"} <= set(track)
        assert len(track["t"]) == len(track["r"]) == len(track["turn"]) > 1
    for element in ("id='turntable'", "id='deck-audio'", "id='arm'", "id='lens'", "id='overview'"):
        assert element in page
    assert "class='chart'" in page and "loud minus quiet" in page
    assert "How it was made" in page and "lowpass_hz" in page
    assert "http://" not in page and "https://" not in page


def test_a_disc_picture_without_its_geometry_falls_back_to_a_drawing(tmp_path):
    project, _ = _project(tmp_path)
    _tone(project.out_dir / "outer_full_mono_best.wav")
    (project.out_dir / "combined_disc_blend.png").write_bytes(b"not read")
    (project.out_dir / "combined_disc_blend.json").write_text("{}")
    page = build_report(project).read_text()
    assert "This is a drawing" in page and "id='turntable'" in page


def test_title_check_names_and_no_note_about_joined_files_when_joining_is_off(tmp_path):
    project, _ = _project(tmp_path)
    (tmp_path / "project.toml").write_text('title = "A <b> side"\n' + PROJECT + "[join]\nenabled = false\n")
    project = load_project(tmp_path / "project.toml")
    _tone(project.out_dir / "joined_outer_middle_full_mono_best.wav")  # older than the layer audio
    for name in ("outer", "middle"):
        _tone(project.out_dir / f"{name}_full_mono_best.wav")
        (project.cache_dir / name / "tracking_report.json").write_text(json.dumps(
            {"n_grooves": 3, "groove_width_px": {"p5": 11, "median": 13.0, "p95": 15}}))
    os.utime(project.out_dir / "joined_outer_middle_full_mono_best.wav", (1, 1))
    page = build_report(project).read_text()
    assert "<title>A &lt;b&gt; side</title>" in page and "<h1>A &lt;b&gt; side</h1>" in page
    assert ">Groove width</td>" in page and ">13.00 px</td>" in page
    assert "Not shown, because" not in page
    assert "<b>mono_best</b>" in page


def _export_module():
    path = Path(__file__).resolve().parents[1] / "export_site.py"
    spec = importlib.util.spec_from_file_location("export_site", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_published_pictures_are_separate_files_and_no_link_is_left_broken(tmp_path):
    export = _export_module()
    project, _ = _project(tmp_path)
    _tone(project.out_dir / "outer_full_mono_best.wav")
    project.debug_dir.mkdir(exist_ok=True)
    Image.new("RGB", (40, 20), "black").save(project.debug_dir / "outer_full_frame00.png")
    report = build_report(project)
    text = report.read_text()
    assert "href='../debug/outer_full_frame00.png'" in text

    site = tmp_path / "docs"
    linked = export.link_debug_pictures(text, report.parent, site, copy=True)
    assert "href='debug/outer_full_frame00.png'" in linked
    assert (site / "debug" / "outer_full_frame00.png").is_file()
    unlinked = export.link_debug_pictures(text, report.parent, site, copy=False)
    assert "outer_full_frame00.png'>" not in unlinked and "click for full size" not in unlinked

    (site / "img").mkdir(parents=True)
    (site / "img" / "0123456789abcdef.jpg").write_bytes(b"from an earlier export")
    (site / "img" / "mine.jpg").write_bytes(b"not ours")
    slim = export.split_out_pictures(linked, site)
    assert "data:image/jpeg" not in slim and "loading='lazy'" in slim
    names = sorted(p.name for p in (site / "img").iterdir())
    assert "mine.jpg" in names and "0123456789abcdef.jpg" not in names
    assert all(f"img/{n}" in slim for n in names if n != "mine.jpg")
