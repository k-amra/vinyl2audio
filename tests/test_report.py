import json

import numpy as np
import pytest
import soundfile as sf

from vinyl2audio import cli, pipeline
from vinyl2audio.qa import metrics
from vinyl2audio.qa.check import layer_qa
from vinyl2audio.settings import load_project
from vinyl2audio.viz.report import build_report

BASE = '[[layers]]\nname = "outer"\nframe_range = [1, 2]\n'
TRACKING = {
    "n_grooves": 3, "rev_len_px": 1000, "v_tx_px": 1.5,
    "loop": {"rise_ok": True, "overlap_fall_rows": 7000},
    "repaired_pct": {"rise": 1.0, "fall": 1.0},
    "groove_width_px": {"p5": 11.0, "median": 13.0, "p95": 15.0},
}


def _tracked(tmp_path):
    """A project whose one layer has every stage output, with stand-in contents."""
    (tmp_path / "project.toml").write_text(BASE)
    project = load_project(tmp_path / "project.toml")
    cache = project.cache_dir / "outer"
    cache.mkdir(parents=True)
    for name in ("meta.json", "registration.json", "fitted_geom_fixcy.json"):
        (cache / name).write_text("{}")
    frames = [{"cx": -100.0, "cy": 50.0}, {"cx": -100.0, "cy": 50.0}, {"cx": -100.0, "cy": 577.0}]
    (cache / "registration_global.json").write_text(json.dumps({"frames": frames}))
    (cache / "tracking_report.json").write_text(json.dumps(TRACKING))
    (cache / "full_matrix.npz").write_bytes(b"result 1")
    project.out_dir.mkdir()
    tone = 0.3 * np.sin(2 * np.pi * 440 * np.arange(48_000) / 48_000)
    for name in ("mono_best", "falling"):
        sf.write(project.out_dir / f"outer_full_{name}.wav", tone, 48_000)
    return project


@pytest.fixture
def measured(monkeypatch):
    """Replace the slow measurement; records how often it ran."""
    calls = []

    def fake(layer, repeat_pair=5):
        calls.append(layer)
        project = metrics._PROJECT
        report = {"rise_ok": True, "balance_no_declick": {"L_over_R_db": 0.2 * len(calls)},
                  "fingerprint": metrics._fingerprint(project, layer, repeat_pair)}
        project.debug_dir.mkdir(exist_ok=True)
        (project.debug_dir / f"{layer}_metrics.json").write_text(json.dumps(report))
        return report

    monkeypatch.setattr(metrics, "compute_metrics", fake)
    return calls


def test_check_reports_a_missing_tilt_output(tmp_path, capsys, measured):
    project = _tracked(tmp_path)
    assert cli.main(["check", str(tmp_path / "project.toml")]) == 0
    (project.cache_dir / "outer" / "fitted_geom_fixcy.json").unlink()
    capsys.readouterr()
    assert cli.main(["check", str(tmp_path / "project.toml")]) == 1
    assert any("tilt" in line and "MISSING" in line for line in capsys.readouterr().out.splitlines())


def test_metrics_are_reused_only_while_they_match_the_results(tmp_path, measured):
    project = _tracked(tmp_path)
    project.debug_dir.mkdir()
    (project.debug_dir / "outer_metrics.json").write_text(
        json.dumps({"rise_ok": True, "balance_no_declick": {"L_over_R_db": 9.0}}))  # left by an old run

    def balance():
        return next(c["value"] for c in layer_qa(project, "outer")[0] if c["name"] == "lr_balance_db")

    assert balance() == 0.2
    assert balance() == 0.2 and len(measured) == 1
    (project.cache_dir / "outer" / "full_matrix.npz").write_bytes(b"result 2")
    assert balance() == 0.4 and len(measured) == 2


def test_failed_measurement_is_a_warning(tmp_path, monkeypatch):
    project = _tracked(tmp_path)

    def broken(layer, repeat_pair=5):
        raise KeyError("dx_from_prev")

    monkeypatch.setattr(metrics, "compute_metrics", broken)
    checks = {c["name"]: c for c in layer_qa(project, "outer")[0]}
    assert checks["metrics"]["status"] == "WARN"
    assert checks["groove_width_px"]["status"] == "PASS"


def test_report_page(tmp_path, measured):
    project = _tracked(tmp_path)
    page = build_report(project).read_text()
    assert "src='outer_full_mono_best.wav'" in page
    assert "outer_full_falling.wav" in page
    assert "data:image/jpeg;base64," in page
    assert "all checks pass" in page
    assert "<td>0\u20131</td><td>-100</td><td>50</td>" in page
    assert "<td>2</td><td>-100</td><td>577</td>" in page
    assert "http://" not in page and "https://" not in page


def test_report_on_an_unprocessed_project(tmp_path):
    (tmp_path / "project.toml").write_text(BASE)
    page = build_report(load_project(tmp_path / "project.toml")).read_text()
    assert "has not been tracked" in page


def test_run_writes_the_report_and_survives_its_failure(tmp_path, monkeypatch):
    (tmp_path / "project.toml").write_text(BASE)
    monkeypatch.setattr(pipeline, "run_project", lambda *a, **k: None)
    report = tmp_path / "output" / "report.html"
    args = ["run", str(tmp_path / "project.toml")]

    assert cli.main(args + ["--no-report"]) == 0 and not report.exists()
    assert cli.main(args) == 0 and report.exists()

    def broken(project):
        raise KeyError("boom")

    monkeypatch.setattr("vinyl2audio.viz.report.build_report", broken)
    assert cli.main(args) == 0
