"""Artifact and quality checks, shared by `vinyl2audio check` and the HTML report."""
from __future__ import annotations

import logging
from pathlib import Path

from vinyl2audio.io import load_json
from vinyl2audio.qa.metrics import build_qa_checks, load_or_compute_metrics
from vinyl2audio.settings import Project

log = logging.getLogger(__name__)


def layer_artifacts(project: Project, layer: str) -> list[tuple[str, Path]]:
    """(stage, the file that stage must have produced), in pipeline order."""
    cache = project.cache_dir / layer
    return [
        ("preprocess", cache / "meta.json"),
        ("register", cache / "registration.json"),
        ("tilt", cache / "fitted_geom_fixcy.json"),
        ("refine", cache / "registration_global.json"),
        ("track", cache / "full_matrix.npz"),
        ("decode", project.out_dir / f"{layer}_full_{project.audio.default_output}.wav"),
    ]


def layer_qa(project: Project, layer: str) -> tuple[list[dict], dict]:
    """(pass/warn checks, metrics) for a tracked layer; both empty if it was not tracked."""
    cache = project.cache_dir / layer
    tr_path = cache / "tracking_report.json"
    if not tr_path.is_file() or not (cache / "full_matrix.npz").is_file():
        return [], {}
    tr = load_json(tr_path)
    failed = None
    try:
        metrics = load_or_compute_metrics(project, layer)
    except Exception as e:  # a failed measurement must show up as a warning, not stop the check
        log.debug("metrics failed for %s", layer, exc_info=True)
        metrics = {}
        failed = {"name": "metrics", "value": type(e).__name__, "status": "WARN",
                  "detail": f"could not measure: {e}"}
    rise_ok = metrics.get("rise_ok", (tr.get("loop") or {}).get("rise_ok", False))
    checks = build_qa_checks({**metrics, "rise_ok": rise_ok}, tr)
    if failed:
        checks.append(failed)
    return checks, metrics
