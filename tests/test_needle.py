"""The needle in the report must sit where the audio was actually read from."""
import json
import os
import sys

import cv2
import numpy as np
import soundfile as sf

from vinyl2audio import pipeline
from vinyl2audio.audio.splice import splice_full_spiral
from vinyl2audio.settings import load_project
from vinyl2audio.viz import disc
from vinyl2audio.viz.needle import layer_track
from vinyl2audio.viz.report import build_report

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


def test_needle_radius_follows_the_spliced_audio(tmp_path):
    project, mats = _project(tmp_path)
    for name, (mat, rev_len) in mats.items():
        fs = rev_len * project.rpm / 60
        spliced, _ = splice_full_spiral(mat, rev_len, 1, 0.0, 0.0, rev_len + 100, fs)
        audio = spliced[::-1] if project.audio.reverse else spliced
        track = layer_track(project, name, len(audio) / fs)
        r_min = -LAYERS[name]["cx"] + 10
        for t, r in zip(track["t"], track["r"]):
            expected = r_min + audio[min(len(audio) - 1, int(t * fs))] - TX
            assert abs(r - expected) < 0.75 * PITCH  # the next turn would be a whole pitch away


def test_needle_hits_the_mark_on_the_rendered_disc(tmp_path, monkeypatch):
    project, _ = _project(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "disc", "--project", str(tmp_path / "project.toml"), "--angle", "37", "--dr", "100",
        "--no-warp", "--no-shade-fix", "--scale", "0.5", "--disc-size", "2048"])
    disc.combine_main()

    geo = json.loads((project.out_dir / "combined_disc_blend.json").read_text())
    image = cv2.imread(str(project.out_dir / "combined_disc_blend.png"), cv2.IMREAD_GRAYSCALE)
    n, _, stats, centres = cv2.connectedComponentsWithStats((image > 200).astype(np.uint8))
    marks = sorted((i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 8),
                   key=lambda i: -np.hypot(*(centres[i] - 1023.5)))
    assert len(marks) == 2

    pipeline.apply_project(project)
    ppr = 0.48 * geo["disc_size"] / geo["r_max"]
    for name, i in zip(("outer", "middle"), marks):
        x, y = centres[i] - 1023.5
        place = geo["layers"][name]
        r = np.hypot(x, y) / ppr - place["radial_shift"]
        turn = (np.arctan2(y, x) / (2 * np.pi) - place["turn_shift"]) % 1.0
        track = layer_track(project, name, 3.0)
        # every moment the needle passes that angle; one of them must be on the mark
        misses = []
        for t_k, turn_k, t_next, r_k, r_next in zip(
                track["t"], track["turn"], track["t"][1:], track["r"], track["r"][1:]):
            dt = ((track["dir"] * (turn - turn_k)) % 1.0) * track["period"]
            if dt <= t_next - t_k:
                misses.append(abs(r_k + (r_next - r_k) * dt / (t_next - t_k) - r))
        assert min(misses) < 6.0, (name, misses)  # full-resolution px; the mark is 18 px wide


def test_warp_coefficients_move_a_point_the_way_the_picture_moved():
    rng = np.random.default_rng(1)
    n_theta, n_r = 2048, 220
    outer = cv2.GaussianBlur(rng.random((n_theta, n_r)).astype(np.float32), (0, 0), 2.0)
    theta = 2 * np.pi * np.arange(n_theta) / n_theta
    # middle = outer displaced by a once-per-turn wobble, plus one bright spot
    map_x = (np.arange(n_r)[None, :] + (7 * np.cos(theta))[:, None]).astype(np.float32)
    map_y = np.broadcast_to(((np.arange(n_theta) + 9 * np.sin(theta)) % n_theta)[:, None],
                            (n_theta, n_r)).astype(np.float32)
    middle = cv2.remap(outer, map_x, np.ascontiguousarray(map_y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    spot_row, spot_col = 300, 110
    cv2.circle(middle, (spot_col, spot_row), 3, 5.0, -1)
    valid = np.ones_like(outer, dtype=bool)

    fit: dict = {}
    warped, _ = disc.refine_and_warp_middle(outer, valid, middle, valid, scale=1.0, fit=fit)
    assert fit, "the warp should have been accepted"

    def wave(q, turn):
        return q[0] + q[1] * np.cos(2 * np.pi * turn) + q[2] * np.sin(2 * np.pi * turn)

    turn = spot_row / n_theta
    turn = turn + wave(fit["turn"], turn)
    predicted = np.array([turn * n_theta, spot_col + wave(fit["dr"], turn)])
    found = np.argwhere(warped > 3.0).mean(axis=0)
    assert np.abs(found - predicted).max() < 1.5, (found, predicted)


def _wav(path, seconds=1.0):
    sf.write(path, np.zeros(int(48_000 * seconds)) + 0.1, 48_000)


def test_left_over_joined_audio_is_not_offered(tmp_path):
    project, _ = _project(tmp_path)
    for name in ("outer", "middle"):
        _wav(project.out_dir / f"{name}_full_mono_best.wav", 3.0)
    joined = project.out_dir / "joined_outer_middle_full_mono_best.wav"
    _wav(joined, 5.0)

    os.utime(joined, (1, 1))
    page = build_report(project).read_text()
    assert "src='joined_outer" not in page and "older than the layer audio" in page

    os.utime(joined)
    page = build_report(project).read_text()
    assert "data-src='joined'" in page
    data = json.loads(page.split("id='needle-data'>")[1].split("</script>")[0])
    assert [s["offset"] for s in data["sources"]["joined"]] == [0.0, 2.0]
    assert "This is a drawing" in page
