"""One HTML page per project: a turntable that follows the audio, checks, audio and pictures.

Written to ``<out_dir>/report.html``. Pictures are embedded; audio is linked by
relative path, so keep the page next to the WAV files.
"""
from __future__ import annotations

import base64
import html
import io
import json
import logging
import os
import time
from dataclasses import asdict
from pathlib import Path
from urllib.parse import quote

import numpy as np
import soundfile as sf
from PIL import Image, ImageChops
from scipy import signal

from vinyl2audio.io import load_json
from vinyl2audio.qa.check import layer_artifacts, layer_qa
from vinyl2audio.settings import Project
from vinyl2audio.viz import stats
from vinyl2audio.viz.needle import layer_track
from vinyl2audio.viz.page import DECK, page

try:  # only there if the audio options patch was applied
    from vinyl2audio.audio.wow import layer_off_centre
except ImportError:
    layer_off_centre = None

log = logging.getLogger(__name__)

_SPAN_DB = 80.0
_SPEC_W, _SPEC_H = 1800, 360

_CHECK_HELP = {
    "rise_ok": "Both groove walls were followed, so there is a second channel.",
    "lr_balance_db": "How much louder one wall is than the other. Near 0 is balanced.",
    "rebuilt_rise_pct": "Share of the rising wall that had to be rebuilt instead of read.",
    "rebuilt_fall_pct": "Share of the falling wall that had to be rebuilt instead of read.",
    "loop_overlap_fall_rows": "How much the last photo overlaps the first, needed to join one turn to the next.",
    "groove_width_px": "Typical distance between the two groove walls in the photos.",
    "metrics": "The quality measurement itself.",
}
# (name a reader understands, unit)
_CHECK_LABEL = {
    "rise_ok": ("Second groove wall", ""),
    "lr_balance_db": ("Left and right balance", " dB"),
    "rebuilt_rise_pct": ("Rising wall rebuilt", " %"),
    "rebuilt_fall_pct": ("Falling wall rebuilt", " %"),
    "loop_overlap_fall_rows": ("Overlap that closes the turn", " rows"),
    "groove_width_px": ("Groove width", " px"),
    "metrics": ("Quality measurement", ""),
}
_VERSION_HELP = {
    "mono_best": "both walls mixed, the cleaner one favoured at each moment",
    "mono_avg": "plain average of both walls",
    "falling": "falling wall only",
    "rising": "rising wall only",
    "stereo": "one wall in each channel",
    "mono_best_nodenoise": "mono_best without noise reduction",
    "mono_best_nn": "mono_best cleaned by a neural denoiser",
}
_STAGE_HELP = {
    "preprocess": "Develops the raw photos and evens out the lighting.",
    "register": "Finds how each photo overlaps the next.",
    "tilt": "Fits the geometry of the camera setup.",
    "refine": "Lines all the photos up again using that geometry.",
    "track": "Follows both walls of every groove.",
    "decode": "Turns the wall movement into sound and cleans it.",
}
_SETTING_HELP = {
    "reverse": "Play the traced signal backwards, because the photos run against the groove.",
    "highpass_hz": "Cuts rumble below this frequency.",
    "lowpass_hz": "Cuts everything above this frequency.",
    "declick_k": "Click threshold. Lower removes more.",
    "decrackle_k": "Threshold for small crackles. Empty means 0.7 times the click threshold.",
    "denoise_db": "The most the noise reducer turns hiss down.",
    "side_highpass_hz": "Removes differences between the channels below this frequency.",
    "default_output": "The version treated as the main one.",
    "declick_near_k": "Lower click threshold right next to damage. Empty means off.",
    "declick_near_ms": "How far \u201cnext to damage\u201d reaches, in milliseconds.",
    "playback_eq_us": "Playback equalisation time constants (bass, turnover, treble), in microseconds.",
    "correct_wow": "Re-time the audio to undo an off-centre groove.",
}


def _data_uri(img: Image.Image, fmt: str, **save) -> str:
    buf = io.BytesIO()
    img.save(buf, fmt, **save)
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}"


def _spectrogram_top(lowpass_hz: float) -> float:
    """A little above the low-pass filter, so the picture is not mostly empty."""
    if not lowpass_hz:
        return 16_000.0
    return float(np.clip(np.ceil(1.4 * lowpass_hz / 1000.0) * 1000.0, 8000.0, 16_000.0))


def _spectrogram(wav: Path, max_hz: float) -> tuple[str, float, float] | None:
    """(JPEG data URI of the whole file, duration in s, top frequency in Hz)."""
    from matplotlib import colormaps

    audio, sr = sf.read(wav, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if len(audio) < 4096:
        return None
    f, _, power = signal.spectrogram(audio, fs=sr, nperseg=2048, noverlap=1024)
    power = power[f <= max_hz]
    top_hz = float(f[f <= max_hz][-1])
    if power.shape[1] > _SPEC_W:  # keep the loudest of each group so short clicks stay visible
        edges = np.linspace(0, power.shape[1], _SPEC_W + 1).astype(int)
        power = np.maximum.reduceat(power, edges[:-1], axis=1)
    db = 10.0 * np.log10(np.maximum(power, 1e-20))
    level = np.clip((db - np.percentile(db, 99.9)) / _SPAN_DB + 1.0, 0.0, 1.0)
    rgb = colormaps["magma"](level[::-1], bytes=True)[..., :3]
    img = Image.fromarray(np.ascontiguousarray(rgb)).resize((_SPEC_W, _SPEC_H), Image.BILINEAR)
    return _data_uri(img, "JPEG", quality=88), len(audio) / sr, top_hz


def _rel_url(path: Path, base: Path) -> str:
    return quote(Path(os.path.relpath(path, base)).as_posix())


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def _table(rows: list[tuple], head: tuple = (), cls: str = "") -> str:
    th = "".join(f"<th>{html.escape(str(c))}</th>" for c in head)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    attrs = f" class='{cls} scroll' tabindex='0'" if cls else ""
    return f"<table{attrs}>{'<tr>' + th + '</tr>' if head else ''}{body}</table>"


def _check_label(name: str) -> str:
    return _CHECK_LABEL.get(name, (name, ""))[0]


def _check_value(check: dict) -> str:
    value = check["value"]
    if isinstance(value, bool):
        return "followed" if value else "lost"
    if isinstance(value, float):
        value = f"{value:.2f}"
    return f"{value}{_CHECK_LABEL.get(check['name'], ('', ''))[1]}"


def _checks_table(checks: list[dict]) -> str:
    rows = "".join(
        f"<tr><td><span class='pill {'pass' if c['status'] == 'PASS' else 'warn'}'>{html.escape(c['status'])}</span></td>"
        f"<td title='{html.escape(c['name'])}'>{html.escape(_check_label(c['name']))}</td>"
        f"<td>{html.escape(_check_value(c))}</td>"
        f"<td class='dim'>{html.escape(_CHECK_HELP.get(c['name'], ''))}<br>{html.escape(c['detail'])}</td></tr>"
        for c in checks)
    return f"<table class='checks'>{rows}</table>"


def _bars(snr: dict) -> str:
    """Bars that start at -10 dB (or the lowest value), so a longer bar is always better."""
    values = [float(v) for v in snr.values()]
    low = min([-10.0, *values])
    span = max([0.0, *values]) - low
    rows = "".join(
        f"<span>{html.escape(str(band).replace('-', chr(8211)).replace('Hz', ' Hz'))}</span>"
        f"<div{' class=' + chr(39) + 'neg' + chr(39) if float(v) < 0 else ''}>"
        f"<i style='width:{100 * (float(v) - low) / span:.1f}%'></i></div><span>{float(v):.1f} dB</span>"
        for band, v in snr.items())
    return f"<div class='bars'>{rows}</div>"


def _numbers(project: Project, layer: str, metrics: dict) -> str:
    tr_path = project.cache_dir / layer / "tracking_report.json"
    if not tr_path.is_file():
        return ""
    tr = load_json(tr_path)
    rows = []
    if "n_grooves" in tr:
        rows.append(("grooves tracked", tr["n_grooves"]))
    if "rev_len_px" in tr:
        rows.append(("rows per revolution", tr["rev_len_px"]))
        rows.append(("rows per second", round(tr["rev_len_px"] * project.rpm / 60.0)))
    if "v_tx_px" in tr:
        rows.append(("radial drift over one revolution (px)", tr["v_tx_px"]))
    w = tr.get("groove_width_px")
    if w:
        rows.append(("groove width px (5% / median / 95%)", f"{w['p5']} / {w['median']} / {w['p95']}"))
    out = _table(rows)
    snr = (metrics.get("repeatability") or {}).get("single_view_snr_db")
    if snr:
        out += ("<h3>Agreement between two neighbouring photos</h3>"
                "<p class='dim'>Signal-to-noise ratio per band: the same stretch of groove read from two photos. "
                "Higher is better; below 0 dB the band is mostly noise.</p>" + _bars(snr))
    return out


def _camera_centres(project: Project, layer: str) -> str:
    path = project.cache_dir / layer / "registration_global.json"
    if not path.is_file():
        return ""
    runs: list[list] = []
    for i, frame in enumerate(load_json(path).get("frames", [])):
        if "cx" not in frame or "cy" not in frame:
            return ""
        centre = (round(float(frame["cx"])), round(float(frame["cy"])))
        if runs and runs[-1][2] == centre:
            runs[-1][1] = i
        else:
            runs.append([i, i, centre])
    rows = [(f"{a}\u2013{b}" if b > a else a, cx, cy) for a, b, (cx, cy) in runs]
    return ("<details><summary>Camera centre used per frame</summary>"
            + _table(rows, ("frames", "cx (px)", "cy (px)"), cls="nums") + "</details>")


def _layer_wavs(project: Project, layer: str) -> tuple[Path | None, list[Path]]:
    """(the version to show first, all versions) of a layer's audio."""
    wavs = sorted(project.out_dir.glob(f"{layer}_full_*.wav"))
    preferred = [f"{layer}_full_{n}.wav" for n in (project.audio.default_output, "falling")]
    main = next((w for name in preferred for w in wavs if w.name == name), wavs[0] if wavs else None)
    return main, wavs


def _player(wav: Path, base: Path, source: str, preload: str = "metadata", ident: str = "") -> str:
    ident = f" id='{ident}'" if ident else ""
    return (f"<audio{ident} data-src='{html.escape(source)}' controls preload='{preload}' "
            f"src='{_rel_url(wav, base)}'></audio>")


def _joined(project: Project) -> tuple[list[Path], list[Path]]:
    """Joined WAVs split into (made from the current layer audio, left over from before)."""
    current, stale = [], []
    prefix = f"joined_{'_'.join(project.layer_names)}_"
    for wav in sorted(project.out_dir.glob("joined_*.wav")):
        parts = [project.out_dir / f"{name}_{wav.stem[len(prefix):]}.wav" for name in project.layer_names]
        fresh = wav.name.startswith(prefix) and all(
            p.is_file() and p.stat().st_mtime <= wav.stat().st_mtime for p in parts)
        (current if fresh else stale).append(wav)
    return current, stale


def _disc_picture(project: Project) -> tuple[dict, str] | None:
    """(geometry, image data URI) of the photographed disc made by viz.disc combine."""
    image = project.out_dir / "combined_disc_blend.png"
    geometry = image.with_suffix(".json")
    if not image.is_file() or not geometry.is_file():
        return None
    geo = load_json(geometry)
    if "disc_size" not in geo or "r_max" not in geo:
        return None
    with Image.open(image) as im:
        im = im.convert("RGB")
        im.thumbnail((2048, 2048))
        uri = _data_uri(im, "JPEG", quality=80)
    return geo, uri


def _disc_drawing(tracks: dict) -> tuple[dict, str]:
    """A plain drawing of the tracked rings, for when there is no disc picture."""
    size = 1000
    r_max = 1.02 * max(max(t["r"]) for t in tracks.values())
    centre, ppr = (size - 1) / 2, 0.48 * size / r_max
    shapes = [f"<circle cx='{centre}' cy='{centre}' r='{0.48 * size}' fill='#161618'/>"]
    for track in tracks.values():
        lo, hi = min(track["r"]) * ppr, max(track["r"]) * ppr
        shapes.append(f"<circle cx='{centre}' cy='{centre}' r='{(lo + hi) / 2:.1f}' fill='none' "
                      f"stroke='#3a3a40' stroke-width='{max(hi - lo, 2):.1f}'/>")
    return {"disc_size": size, "r_max": r_max, "layers": {}}, "".join(shapes)


def _versions(wavs: list[Path], prefix: str, main: Path, base: Path) -> list[dict]:
    ordered = [main] + [w for w in wavs if w != main]
    return [{"name": stats.variant(w, prefix), "url": _rel_url(w, base)} for w in ordered]


def _deck(project: Project, base: Path) -> str:
    """The turntable: a tonearm that follows whichever player is running."""
    tracks, mains, durations, versions, scope = {}, {}, {}, {}, {}
    for layer in project.layer_names:
        main, wavs = _layer_wavs(project, layer)
        if main is None:
            continue
        info = sf.info(str(main))
        durations[layer] = info.frames / info.samplerate
        track = layer_track(project, layer, durations[layer])
        stereo = next((w for w in wavs if w.name == f"{layer}_full_stereo.wav"), main)
        wave = stats.scope_data(stereo) if track else None
        if wave:
            tracks[layer], scope[layer], mains[layer] = track, wave, main
            versions[layer] = _versions(wavs, f"{layer}_full_", main, base)
    if not tracks:
        return ""

    sources = {name: [{"layer": name, "from": 0.0, "offset": 0.0}] for name in tracks}
    joined, _ = _joined(project)
    default = [w for w in joined if w.stem.endswith(f"_full_{project.audio.default_output}")]
    if default and all(name in tracks for name in project.layer_names):
        info = sf.info(str(default[0]))
        total = info.frames / info.samplerate
        spare = (sum(durations.values()) - total) / max(1, len(project.layer_names) - 1)
        segments, start = [], 0.0
        for name in project.layer_names:
            segments.append({"layer": name, "offset": start,
                             "from": start + max(spare, 0.0) / 2 if segments else 0.0})
            start += durations[name] - spare
        sources = {"joined": segments, **sources}
        prefix = f"joined_{'_'.join(project.layer_names)}_full_"
        same_length = [w for w in joined if abs(sf.info(str(w)).frames / sf.info(str(w)).samplerate - total) < 0.5]
        versions = {"joined": _versions(same_length, prefix, default[0], base), **versions}

    picture = _disc_picture(project)
    geo, content = picture or _disc_drawing(tracks)
    for name, track in tracks.items():
        track.update(geo.get("layers", {}).get(name, {}))
    size = geo["disc_size"]
    if picture:
        record = f"<img alt='Photographed record' src='{content}'>"
    else:
        record = f"<svg viewBox='0 0 {size} {size}'>{content}</svg>"
    data = {"size": size, "rMax": geo["r_max"], "tracks": tracks, "sources": sources,
            "versions": versions, "scope": scope}
    note = "" if picture else (
        "<p class='dim'>This is a drawing. For your photographed disc, run "
        "<code>python -m vinyl2audio.viz.disc combine</code> once (with the options you used before, "
        "such as <code>--allow-gap</code>), then <code>vinyl2audio report</code>.</p>")
    inner = min(min(t["r"]) for t in tracks.values()) * 480 / geo["r_max"]
    label = _strobe_dots() if (picture and geo.get("has_label")) else _label(project, list(tracks), inner)
    deck = DECK.replace("@RECORD@", record).replace("@LABEL@", label)
    payload = json.dumps(data).replace("</", "<" + chr(92) + "/")
    return (f"<h2 id='deck'>Turntable</h2>{deck}{note}"
            f"<script type='application/json' id='needle-data'>{payload}</script>")


def _strobe_dots() -> str:
    return "".join(
        f"<circle cx='{500 + 494 * np.cos(a):.1f}' cy='{500 + 494 * np.sin(a):.1f}' r='3' fill='#8d8d96'/>"
        for a in np.arange(72) * 2 * np.pi / 72)


def _label(project: Project, layers: list[str], inner: float) -> str:
    """The paper label and strobe dots, which turn with the record."""
    radius = float(np.clip(inner - 18, 90, 205))
    scale = radius / 200.0
    dots = _strobe_dots()
    parts = " \u00b7 ".join(layers)  # outside the f-string: Python 3.11 allows no backslash inside one
    name = project.root.name
    name = name if len(name) <= 20 else name[:19] + "\u2026"
    return (
        f"{dots}<g transform='translate(500 500) scale({scale:.3f})' text-anchor='middle' "
        "font-family='system-ui,sans-serif'>"
        "<circle r='200' fill='#b9402f'/><circle r='188' fill='none' stroke='#f3e3c3' stroke-width='3'/>"
        "<text y='-112' font-size='30' font-weight='700' letter-spacing='5' fill='#f3e3c3'>VINYL2AUDIO</text>"
        f"<text y='-60' font-size='24' fill='#f3e3c3'>{html.escape(name)}</text>"
        f"<text y='92' font-size='58' font-weight='800' fill='#fff'>{project.rpm:g} RPM</text>"
        f"<text y='138' font-size='24' fill='#f3e3c3'>{html.escape(parts)}</text>"
        "<path d='M-150 -20 H-44 M44 -20 H150' stroke='#f3e3c3' stroke-width='3'/></g>")


def _spec_block(main: Path, key: str, source: str, label: str, max_hz: float) -> str:
    spec = _spectrogram(main, max_hz)
    if not spec:
        return ""
    uri, duration, top_hz = spec
    ticks = "".join(f"<span>{_clock(duration * i / 6)}</span>" for i in range(7))
    return (f"<p class='dim'>Spectrogram, 0 to {top_hz / 1000:.0f} kHz (bottom to top). "
            "Click it to play from that moment.</p>"
            f"<div class='spec' data-audio='a-{key}' data-src='{html.escape(source)}' "
            f"data-duration='{duration:.3f}' data-top-hz='{top_hz:.1f}'>"
            f"<img src='{uri}' width='{_SPEC_W}' height='{_SPEC_H}' alt='Spectrogram of {html.escape(label)}'>"
            "<i></i><em></em></div>"
            f"<div class='ticks'>{ticks}</div>")


def _caption(name: str) -> str:
    text = _VERSION_HELP.get(name, "")
    return f"<b>{html.escape(name)}</b>" + (f" <span class='dim'>{html.escape(text)}</span>" if text else "")


def _audio(project: Project, layer: str, base: Path, key: str) -> str:
    main, wavs = _layer_wavs(project, layer)
    if main is None:
        return "<p>No audio decoded for this layer.</p>"
    prefix = f"{layer}_full_"
    name = stats.variant(main, prefix)
    out = ["<h3>Listen</h3>", f"<p>{_caption(name)}</p>",
           _player(main, base, layer, ident=f"a-{key}"),
           _spec_block(main, key, layer, f"{layer} {name}", _spectrogram_top(project.audio.lowpass_hz))]
    others = [w for w in wavs if w != main]
    if others:
        out.append("<details><summary>Other versions</summary>" + "".join(
            f"<p>{_caption(stats.variant(w, prefix))}<br>{_player(w, base, layer, preload='none')}</p>"
            for w in others) + "</details>")

    entries = []
    for wav in [main] + others:
        measured = stats.analyse(wav)
        if measured:
            entries.append((stats.variant(wav, prefix), measured))
    if entries:
        first = entries[0][0]
        shown = (first, f"{first}_nodenoise", f"{first}_nn")
        cutoffs = (project.audio.highpass_hz, project.audio.lowpass_hz)
        out.append("<h3>Sound</h3>" + stats.spectrum_chart(entries, shown, cutoffs=cutoffs) + stats.versions_table(entries))
    return "".join(out)


def _figure(png: Path, base: Path, quality: int) -> str:
    """A linked, smaller copy of a debug picture, without its white margins."""
    with Image.open(png) as im:
        im = im.convert("RGB")
        ink = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).convert("L")
        box = ink.point(lambda v: 255 if v > 8 else 0).getbbox()
        if box:
            im = im.crop((max(box[0] - 8, 0), max(box[1] - 8, 0),
                          min(box[2] + 8, im.width), min(box[3] + 8, im.height)))
        im.thumbnail((1600, 1600))
        uri, (width, height) = _data_uri(im, "JPEG", quality=quality), im.size
    return (f"<figure><a href='{_rel_url(png, base)}'><img src='{uri}' width='{width}' height='{height}' "
            f"alt='{html.escape(png.stem)}'></a>"
            f"<figcaption>{html.escape(png.name)} (click for full size)</figcaption></figure>")


def _overlays(project: Project, layer: str, base: Path) -> str:
    figures = [_figure(png, base, 85) for png in sorted(project.debug_dir.glob(f"{layer}_full_frame*.png"))]
    out = ""
    if figures:
        out += "<h3>Tracked groove walls</h3><div class='figs'>" + "".join(figures) + "</div>"
    paths = [project.debug_dir / "viz" / name for name in (f"{layer}_dashboard.png", f"{layer}_groove_map.png")]
    diagnostics = [_figure(png, base, 82) for png in paths if png.is_file()]
    if diagnostics:
        out += ("<details><summary>Diagnostics (dashboard &amp; groove map)</summary><div class='figs'>"
                + "".join(diagnostics) + "</div></details>")
    return out


def _tile(value, label: str) -> str:
    return f"<div class='tile'><b>{html.escape(str(value))}</b><span>{html.escape(label)}</span></div>"


def _layer_facts(project: Project, layer: str) -> dict:
    """Counts and sizes of one layer, whatever is available."""
    facts: dict = {}
    cache = project.cache_dir / layer
    main, _ = _layer_wavs(project, layer)
    if main is not None:
        info = sf.info(str(main))
        facts["seconds"] = info.frames / info.samplerate
    if (cache / "tracking_report.json").is_file():
        report = load_json(cache / "tracking_report.json")
        if "n_grooves" in report:
            facts["grooves"] = report["n_grooves"]
        if "groove_width_px" in report:
            facts["width"] = report["groove_width_px"].get("median")
    if (cache / "registration_global.json").is_file():
        frames = load_json(cache / "registration_global.json").get("frames")
        if frames:
            facts["photos"] = len(frames)
    return facts


def _layer_tiles(project: Project, facts: dict) -> str:
    tiles = []
    if "seconds" in facts:
        tiles.append(_tile(_clock(facts["seconds"]), "playing time"))
        tiles.append(_tile(f"{facts['seconds'] * project.rpm / 60:.0f}", "turns of the record"))
    if "grooves" in facts:
        tiles.append(_tile(facts["grooves"], "grooves tracked"))
    if "photos" in facts:
        tiles.append(_tile(facts["photos"], "photos used"))
    if facts.get("width") is not None:
        tiles.append(_tile(f"{facts['width']} px", "median groove width"))
    return f"<div class='tiles'>{''.join(tiles)}</div>" if tiles else ""


def _off_centre(project: Project, layer: str) -> str:
    npz = project.cache_dir / layer / "full_matrix.npz"
    if layer_off_centre is None or not npz.is_file():
        return ""
    try:
        with np.load(npz) as d:
            fall, rise = d["mat_fall"].astype(np.float64), d["mat_rise"].astype(np.float64)
            rev_len = int(d["rev_len"][0])
            stereo = bool(d["rise_ok"][0]) if "rise_ok" in d else True
        walls = [fall]
        if stereo:
            both = np.isfinite(fall) & np.isfinite(rise)
            walls = [np.where(both, fall, np.nan), np.where(both, rise, np.nan)]
        fit = layer_off_centre(project.cache_dir / layer, walls, rev_len)
    except Exception:  # an extra figure must not stop the report
        log.debug("off-centre estimate failed for %s", layer, exc_info=True)
        return ""
    if fit is None:
        return ""
    if not fit.significant:
        verdict = "too uncertain to act on"
    elif project.audio.correct_wow:
        verdict = "corrected in the decoded audio"
    else:
        verdict = "not corrected; set correct_wow = true under [audio] to try it"
    return ("<h3>Off-centre groove</h3>" + _table([
        ("offset of the groove spiral", f"{fit.amp_px:.1f} \u00b1 {fit.stderr_px:.1f} px"),
        ("speed swing once per turn", f"\u00b1{100 * fit.speed_swing:.3f} %"),
        ("status", verdict)])
        + "<p class='dim'>A warped disc looks the same in the photos, so judge the correction by ear.</p>")


def _size(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.1f} kB" if n >= 1e3 else f"{n} B"


def _setting(name: str, value) -> str:
    if value is None:
        return "automatic" if name == "decrackle_k" else "off"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (tuple, list)):
        return ", ".join(f"{x:g}" for x in value)
    return str(value)


def _made(project: Project) -> str:
    """When each stage ran and with which audio settings."""
    out = ["<h2 id='made'>How it was made</h2>"]
    for layer in project.layer_names:
        rows = []
        for stage, path in layer_artifacts(project, layer):
            if path.is_file():
                info = path.stat()
                when = time.strftime("%Y-%m-%d %H:%M", time.localtime(info.st_mtime))
                size = _size(info.st_size)
            else:
                when, size = "missing", ""
            rows.append((stage, _STAGE_HELP.get(stage, ""), path.name, when, size))
        out.append(f"<h3>Stages: {html.escape(layer)}</h3>"
                   + _table(rows, ("stage", "what it does", "main output", "written", "size"), cls="stages"))
    settings = [(k, _setting(k, v), _SETTING_HELP.get(k, "")) for k, v in asdict(project.audio).items()]
    out.append("<h3>Audio settings</h3>"
               "<p class='dim'>Current values in project.toml. Audio decoded before a change still has the old ones.</p>"
               + _table(settings, ("setting", "value", "meaning"), cls="settings"))
    return "".join(out)


def _title(project: Project) -> str:
    """title in project.toml, else in the disc picture's JSON, else a plain one."""
    if project.title:
        return project.title
    disc_meta = project.out_dir / "combined_disc_blend.json"
    if disc_meta.is_file():
        try:
            return str(load_json(disc_meta).get("title") or "Record report")
        except Exception:  # a broken picture file must not stop the report
            log.debug("could not read %s", disc_meta, exc_info=True)
    return "Record report"


def build_report(project: Project) -> Path:
    """Write <out_dir>/report.html for every layer of the project and return its path."""
    project.out_dir.mkdir(parents=True, exist_ok=True)
    target = project.out_dir / "report.html"
    base = target.parent
    sections, summary, all_facts, results = [], [], [], []
    for i, layer in enumerate(project.layer_names):
        missing = [stage for stage, path in layer_artifacts(project, layer) if not path.is_file()]
        checks, metrics = layer_qa(project, layer)
        results += [c["status"] == "PASS" for c in checks]
        warnings = [_check_label(c["name"]).lower() for c in checks if c["status"] != "PASS"]
        problems = ([f"missing output from: {', '.join(missing)}"] if missing else []) + (
            [f"warnings: {', '.join(warnings)}"] if warnings else [])
        status = "; ".join(problems) or "all checks pass"
        summary.append(
            f"<tr><td><a href='#l{i}'>{html.escape(layer)}</a></td>"
            f"<td class='{'warn' if problems else 'pass'}'>{html.escape(status)}</td></tr>")
        facts = _layer_facts(project, layer)
        all_facts.append(facts)
        numbers = _numbers(project, layer, metrics)
        sections.append(
            f"<h2 id='l{i}'>{html.escape(layer)}</h2>"
            + _layer_tiles(project, facts)
            + (_checks_table(checks) if checks else "<p>This layer has not been tracked.</p>")
            + _audio(project, layer, base, f"l{i}")
            + _off_centre(project, layer)
            + ("<h3>Numbers</h3>" + numbers if numbers else "")
            + _camera_centres(project, layer)
            + _overlays(project, layer, base))

    joined, stale = _joined(project)
    default = f"_full_{project.audio.default_output}"
    deck = _deck(project, base)
    joined_main = next((w for w in joined if w.stem.endswith(default)), None)
    joined_spec = (_spec_block(joined_main, "joined", "joined", "the whole record",
                               _spectrogram_top(project.audio.lowpass_hz)) if joined_main else "")
    prefix = f"joined_{'_'.join(project.layer_names)}_full_"
    files = "".join(
        f"<p>{_caption(stats.variant(w, prefix))}<br>"
        f"{_player(w, base, 'joined' if w.stem.endswith(default) else '', 'none', 'a-joined' if w == joined_main else '')}</p>"
        for w in joined)
    if files:
        files = f"{joined_spec}<details><summary>Whole-record files</summary>{files}</details>"
    if stale and project.join.enabled:  # with joining off, old joined files are not worth a mention
        files += ("<p class='dim'>Not shown, because they are older than the layer audio: "
                  + html.escape(", ".join(w.name for w in stale)) + "</p>")

    totals = [_tile(len(project.layer_names), "parts of the record"),
              _tile(_clock(sum(f.get("seconds", 0.0) for f in all_facts)), "playing time"),
              _tile(sum(f.get("grooves", 0) for f in all_facts), "grooves tracked"),
              _tile(sum(f.get("photos", 0) for f in all_facts), "photos used"),
              _tile(f"{project.rpm:g}", "revolutions per minute"),
              _tile(f"{sum(results)} / {len(results)}" if results else "\u2013", "checks passed")]
    links = ([("#deck", "Turntable")] if deck else []) + [("#summary", "Overview")] + [
        (f"#l{i}", layer) for i, layer in enumerate(project.layer_names)] + [("#made", "How it was made")]
    nav = "".join(f"<a href='{href}'>{html.escape(text)}</a>" for href, text in links)
    photos = sum(f.get("photos", 0) for f in all_facts)
    lede = (f"This sound was read from {f'{photos} ' if photos else ''}close-up photographs of a record\u2019s "
            "grooves, not played with a needle.")
    title = _title(project)
    body = (f"<h1>{html.escape(title)}</h1><p class='lede'>{html.escape(lede)}</p>"
            f"<p class='dim'>Report made {time.strftime('%Y-%m-%d %H:%M')}</p><nav>{nav}</nav>{deck}{files}"
            f"<h2 id='summary'>Overview</h2><div class='tiles'>{''.join(totals)}</div>"
            f"<table>{''.join(summary)}</table>{''.join(sections)}{_made(project)}")
    target.write_text(page(body, title, lede), encoding="utf-8")
    return target
