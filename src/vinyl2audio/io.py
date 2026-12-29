"""JSON persistence and registration loading (no silent fallbacks)."""
from __future__ import annotations

import json
from pathlib import Path


class PipelineError(RuntimeError):
    """Actionable pipeline failure (missing inputs, invalid state); shown cleanly by the CLI."""


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_registration_global(layer_cache: Path, project_name_hint: str = "") -> tuple[Path, dict]:
    """Load the groove-refined registration. Never falls back to registration.json."""
    path = Path(layer_cache) / "registration_global.json"
    if not path.exists():
        hint = project_name_hint or "<project.toml>"
        raise PipelineError(
            f"Missing {path}; run `vinyl2audio refine {hint}` first "
            "(no silent fallback to registration.json)."
        )
    return path, load_json(path)
