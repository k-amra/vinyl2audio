"""Typed project settings loaded from ``project.toml`` (stdlib ``tomllib``).

Code defaults here mirror today's ``config.py`` / ``track_and_decode_full.py``
constants exactly; a ``project.toml`` may override them per project (e.g.
``audio.declick_k = 12.0`` while the code default stays ``8.0``).
Directory settings resolve relative to the ``project.toml`` file, not the CWD.
"""
from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

_FRAME_RE = re.compile(r"^DSC0*(\d+)\.arw$", re.IGNORECASE)


@dataclass(frozen=True)
class LayerSpec:
    name: str
    frame_range: tuple[int, int] | None = None  # inclusive DSC numbers, flat raw_dir
    photos: str | None = None  # glob relative to raw_dir

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("layer requires a non-empty name")
        if (self.frame_range is None) == (self.photos is None):
            raise ValueError(f"layer '{self.name}': set exactly one of frame_range / photos")
        if self.frame_range is not None:
            lo, hi = self.frame_range
            if lo > hi:
                raise ValueError(f"layer '{self.name}': frame_range start {lo} > end {hi}")

    def discover(self, project: Project) -> list[Path]:
        """Photo files for this layer, sorted by frame number/name."""
        if self.frame_range is not None:
            lo, hi = self.frame_range
            hits: list[tuple[int, Path]] = []
            for p in project.raw_dir.iterdir():
                m = _FRAME_RE.match(p.name)
                if m and lo <= int(m.group(1)) <= hi:
                    hits.append((int(m.group(1)), p))
            return [p for _, p in sorted(hits)]
        assert self.photos is not None
        from vinyl2audio.imaging.raw import find_photos_by_glob

        return find_photos_by_glob(project.raw_dir, self.photos)


@dataclass(frozen=True)
class PreprocessSettings:
    use_channel: str = "green"
    flatfield_sigma: float = 140.0
    demosaic: str = "ahd"
    flatfield_clip: float | None = None  # omit in TOML (no null literal) for None


@dataclass(frozen=True)
class RegistrationSettings:
    reg_scale: float = 0.25


@dataclass(frozen=True)
class TrackingSettings:
    search_radius_frac: float = 0.45
    min_peak_dist_frac: float = 0.45
    rise_cap: float = 0.6
    rise_prep: str = "cap"  # cap | tanh
    fall_prep: str = "sqrt"  # none | sqrt | log2
    readout: str = "blend_shape"  # blend_shape | edge | shape
    hh_frac: float = 0.30
    wall_width: float = 11.0
    rise_snap_r: int = 5
    rise_track_r: int = 3
    width_fault_px: float = 3.5
    width_step_px: float = 1.5
    shape_half_widths: tuple[int, ...] = (3, 6, 10)
    shape_weight: float = 0.5
    edge_step_min: float = 0.35
    conflict_px: float = 5.0
    fall_wide_r: int = 12
    default_half_sep: int = 6
    close_w: int = 1
    dp_radius: int = 7
    pred_alpha: float = 0.20

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape_half_widths", tuple(int(x) for x in self.shape_half_widths))
        if self.rise_prep not in ("cap", "tanh"):
            raise ValueError(f"tracking.rise_prep must be cap|tanh, got {self.rise_prep!r}")
        if self.fall_prep not in ("none", "sqrt", "log2"):
            raise ValueError(f"tracking.fall_prep must be none|sqrt|log2, got {self.fall_prep!r}")
        if self.readout not in ("blend_shape", "edge", "shape"):
            raise ValueError(f"tracking.readout invalid: {self.readout!r}")


@dataclass(frozen=True)
class AudioSettings:
    reverse: bool = True
    highpass_hz: float = 40.0
    lowpass_hz: float = 5500.0
    declick_k: float = 8.0  # code default; project.toml overrides per project (12.0)
    decrackle_k: float | None = None  # None means 0.7 * declick_k
    denoise_db: float = 9.0
    side_highpass_hz: float = 150.0
    default_output: str = "mono_best"
    declick_near_k: float | None = None  # lower threshold next to detected damage; None = off
    declick_near_ms: float = 2.0
    playback_eq_us: tuple[float, ...] = (3180.0, 318.0, 75.0)  # RIAA
    correct_wow: bool = False  # re-time for an off-centre groove

    def __post_init__(self) -> None:
        eq = tuple(float(t) for t in self.playback_eq_us)
        if len(eq) != 3 or eq[0] <= 0 or eq[1] <= 0 or eq[2] < 0:
            raise ValueError("audio.playback_eq_us needs three time constants [bass, turnover, treble], "
                             f"the last may be 0; got {list(eq)}")
        object.__setattr__(self, "playback_eq_us", eq)

    @property
    def effective_decrackle_k(self) -> float:
        return 0.7 * self.declick_k if self.decrackle_k is None else self.decrackle_k


@dataclass(frozen=True)
class JoinSettings:
    enabled: bool = True
    gap_sec: float | None = None
    mode: str = "xfade"  # xfade | average
    fix_drift: bool = False
    max_ov_sec: float = 60.0
    min_ov_sec: float = 2.0
    min_ncc: float = 0.25
    min_uniq: float = 1.4

    def __post_init__(self) -> None:
        if self.mode not in ("xfade", "average"):
            raise ValueError(f"join.mode must be xfade|average, got {self.mode!r}")


@dataclass(frozen=True)
class Project:
    root: Path
    raw_dir: Path
    cache_dir: Path
    debug_dir: Path
    out_dir: Path
    layers: tuple[LayerSpec, ...] = ()
    rpm: float = 45.0
    output_sr: int = 48000
    preprocess: PreprocessSettings = field(default_factory=PreprocessSettings)
    registration: RegistrationSettings = field(default_factory=RegistrationSettings)
    tracking: TrackingSettings = field(default_factory=TrackingSettings)
    audio: AudioSettings = field(default_factory=AudioSettings)
    join: JoinSettings = field(default_factory=JoinSettings)
    title: str = ""  # heading of the HTML report

    @property
    def layer_names(self) -> tuple[str, ...]:
        return tuple(l.name for l in self.layers)

    def layer(self, name: str) -> LayerSpec:
        for l in self.layers:
            if l.name == name:
                return l
        raise ValueError(f"unknown layer '{name}'; project defines: {', '.join(self.layer_names) or '(none)'}")


def _build(cls, table: dict, section: str):
    known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
    extra = set(table) - known
    if extra:
        raise ValueError(f"[{section}] unknown keys: {', '.join(sorted(extra))}")
    return cls(**table)


def load_project(path: str | Path) -> Project:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"project file not found: {p}")
    with p.open("rb") as fh:
        data = tomllib.load(fh)
    root = p.resolve().parent

    top = {"rpm", "output_sr", "raw_dir", "cache_dir", "debug_dir", "out_dir", "layers",
           "preprocess", "registration", "tracking", "audio", "join", "title"}
    if set(data) - top:
        raise ValueError(f"project.toml unknown keys or sections: {', '.join(sorted(set(data) - top))}")

    def rel(key: str, default: str) -> Path:
        v = Path(str(data.get(key, default)))
        return v if v.is_absolute() else root / v

    raw_layers = data.get("layers") or []
    if not raw_layers:
        raise ValueError("project.toml must define at least one [[layers]] entry")
    layers: list[LayerSpec] = []
    for entry in raw_layers:
        if set(entry) - {"name", "frame_range", "photos"}:
            raise ValueError(f"[[layers]] unknown keys: {', '.join(sorted(set(entry) - {'name', 'frame_range', 'photos'}))}")
        if "name" not in entry:
            raise ValueError("[[layers]] entry missing 'name'")
        fr = entry.get("frame_range")
        layers.append(LayerSpec(
            name=str(entry["name"]),
            frame_range=(int(fr[0]), int(fr[1])) if fr is not None else None,
            photos=str(entry["photos"]) if entry.get("photos") is not None else None,
        ))
    names = [l.name for l in layers]
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate layer names in project.toml: {names}")

    return Project(
        root=root,
        raw_dir=rel("raw_dir", "scan"),
        cache_dir=rel("cache_dir", "cache"),
        debug_dir=rel("debug_dir", "debug"),
        out_dir=rel("out_dir", "output"),
        layers=tuple(layers),
        rpm=float(data.get("rpm", 45.0)),
        output_sr=int(data.get("output_sr", 48000)),
        title=str(data.get("title", "")),
        preprocess=_build(PreprocessSettings, data.get("preprocess", {}), "preprocess"),
        registration=_build(RegistrationSettings, data.get("registration", {}), "registration"),
        tracking=_build(TrackingSettings, data.get("tracking", {}), "tracking"),
        audio=_build(AudioSettings, data.get("audio", {}), "audio"),
        join=_build(JoinSettings, data.get("join", {}), "join"),
    )


def default_project_path(explicit: str | Path | None = None, start: Path | None = None) -> Path | None:
    """Explicit path, else ``project.toml`` under ``start`` (default CWD) if present."""
    if explicit is not None:
        return Path(explicit)
    cand = (Path(start) if start is not None else Path.cwd()) / "project.toml"
    return cand if cand.is_file() else None


def resolve_npy_path(raw_npy: str | Path, project: Project) -> Path:
    """Resolve a legacy CWD-relative ``"npy"`` entry (e.g. from meta/registration JSON).

    Relative entries were written against the repo root, so resolve against
    ``project.root`` first, then ``cache_dir``, then any layer ``frames/`` dir.
    """
    p = Path(raw_npy)
    if p.is_absolute():
        return p
    cand = project.root / p
    if cand.exists():
        return cand
    cand2 = project.cache_dir / p
    if cand2.exists():
        return cand2
    if project.cache_dir.is_dir():
        hits = sorted(project.cache_dir.glob(f"*/frames/{p.name}"))
        if hits:
            return hits[0]
    return cand
