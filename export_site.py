"""Export vinyl2audio's report.html + compressed audio into a static folder for GitHub/GitLab Pages."""
from __future__ import annotations

import argparse
import base64
import hashlib
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import quote, unquote

_AUDIO_URL_RE = re.compile(
    r"""(?P<prefix>(?:src\s*=\s*['"]|"url"\s*:\s*"))(?P<url>[^'"]+?\.wav)(?P<suffix>['"])""",
    re.IGNORECASE,
)
# a linked debug picture: <a href='../debug/x.png'><img ...></a><figcaption>x.png (click for full size)</figcaption>
_DEBUG_LINK_RE = re.compile(
    r"""<a href='(?P<url>[^':#]+\.png)'>(?P<img><img[^>]*>)</a><figcaption>(?P<caption>[^<]*)</figcaption>""",
    re.IGNORECASE,
)
_DATA_IMG_RE = re.compile(
    r"""<img(?P<before>[^>]*?) src='data:image/(?P<kind>jpeg|png);base64,(?P<data>[A-Za-z0-9+/=]+)'""")
_OWN_IMG_RE = re.compile(r"^[0-9a-f]{16}\.(jpg|png)$")
_CODECS = {"opus": ["-c:a", "libopus", "-vbr", "on", "-application", "audio"],
           "m4a": ["-c:a", "aac", "-movflags", "+faststart"]}


def _channels(wav: Path) -> int:
    """Detect channel count via ffprobe (defaults to 2 if unavailable)."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 2
    res = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=channels", "-of", "csv=p=0", str(wav)],
        capture_output=True, text=True, check=False,
    )
    try:
        return max(1, int(res.stdout.strip()))
    except ValueError:
        return 2


def _encode(src: Path, dst: Path, stereo_kbps: int, mono_kbps: int, force: bool) -> None:
    if dst.is_file() and not force and dst.stat().st_mtime >= src.stat().st_mtime:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    ch = _channels(src)
    kbps = stereo_kbps if ch >= 2 else mono_kbps
    # written under another name first: a half-written file would pass the date check above next time
    part = dst.with_name(f"{dst.stem}.part{dst.suffix}")
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
         *_CODECS[dst.suffix[1:]], "-b:a", f"{kbps}k", str(part)],
        check=True,
    )
    part.replace(dst)
    print(
        f"  {src.name} -> {dst.name} ({ch}ch, {kbps} kbps): "
        f"{src.stat().st_size / 1e6:.1f} MB -> {dst.stat().st_size / 1e6:.1f} MB"
    )


def link_debug_pictures(page: str, src_dir: Path, dest: Path, copy: bool) -> str:
    """Copy the full-size pictures into <dest>/debug/, or drop the links, so none is left broken."""
    def swap(m: re.Match[str]) -> str:
        source = (src_dir / unquote(m.group("url"))).resolve()
        if copy and source.is_file():
            target = dest / "debug" / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            return (f"<a href='{quote('debug/' + source.name)}'>{m.group('img')}</a>"
                    f"<figcaption>{m.group('caption')}</figcaption>")
        return f"{m.group('img')}<figcaption>{m.group('caption').replace(' (click for full size)', '')}</figcaption>"

    return _DEBUG_LINK_RE.sub(swap, page)


def split_out_pictures(page: str, dest: Path) -> str:
    """Move the embedded pictures into <dest>/img/ so the page itself arrives quickly."""
    folder = dest / "img"
    used: set[str] = set()

    def swap(m: re.Match[str]) -> str:
        raw = base64.b64decode(m.group("data"))
        name = f"{hashlib.sha256(raw).hexdigest()[:16]}.{'jpg' if m.group('kind') == 'jpeg' else 'png'}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(raw)
        used.add(name)
        # the record is at the top of the page; everything else can wait until it is scrolled to
        lazy = "" if "Photographed record" in m.group("before") else " loading='lazy' decoding='async'"
        return f"<img{m.group('before')}{lazy} src='img/{name}'"

    page = _DATA_IMG_RE.sub(swap, page)
    if folder.is_dir():  # pictures of an earlier export
        for old in folder.iterdir():
            if _OWN_IMG_RE.match(old.name) and old.name not in used:
                old.unlink()
    return page


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Package report.html with compressed audio for static hosting.")
    p.add_argument("--report", type=Path, default=Path("output/report.html"),
                   help="Path to report.html (default: output/report.html)")
    p.add_argument("--dest", type=Path, default=Path("docs"),
                   help="Output folder (use 'docs' for GitHub Pages, 'public' for GitLab Pages)")
    p.add_argument("--format", choices=sorted(_CODECS), default="opus",
                   help="opus is smaller; m4a (AAC) also plays on Apple devices older than 2025")
    p.add_argument("--stereo-kbps", type=int, default=128, help="bitrate for stereo files")
    p.add_argument("--mono-kbps", type=int, default=96, help="bitrate for mono files")
    p.add_argument("--copy-debug", action=argparse.BooleanOptionalAction, default=True,
                   help="copy the full-size debug PNGs into <dest>/debug/ (without it, they are not linked)")
    p.add_argument("--inline-images", action="store_true", help="keep the pictures inside index.html")
    p.add_argument("--force", action="store_true", help="Re-encode even if the output is newer than the WAV")
    args = p.parse_args(argv)

    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found on PATH; install ffmpeg first.")
    if not args.report.is_file():
        raise SystemExit(f"Missing report: {args.report}")

    src_dir = args.report.parent
    dest = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    html_text = args.report.read_text(encoding="utf-8")
    suffix = "." + args.format

    # Collect unique referenced .wav URLs (skips stale/unreferenced WAVs)
    seen: dict[str, Path] = {}
    for m in _AUDIO_URL_RE.finditer(html_text):
        url = m.group("url")
        if url not in seen:
            seen[url] = (src_dir / unquote(url)).resolve()

    if not seen:
        raise SystemExit("No .wav links found in report.html.")

    print(f"Converting {len(seen)} audio file(s) to {args.format} in {dest}/ ...")
    total_wav = 0
    total_out = 0
    for url, wav_path in seen.items():
        if not wav_path.is_file():
            raise SystemExit(f"Referenced WAV missing: {wav_path}")
        out_path = dest / Path(unquote(url)).with_suffix(suffix)
        _encode(wav_path, out_path, args.stereo_kbps, args.mono_kbps, args.force)
        total_wav += wav_path.stat().st_size
        total_out += out_path.stat().st_size

    # Rewrite only audio URLs inside src=... and "url": "..."
    def _swap_audio(m: re.Match[str]) -> str:
        new_url = re.sub(r"\.wav$", suffix, m.group("url"), flags=re.IGNORECASE)
        return f"{m.group('prefix')}{new_url}{m.group('suffix')}"

    out_html = _AUDIO_URL_RE.sub(_swap_audio, html_text)
    out_html = link_debug_pictures(out_html, src_dir, dest, args.copy_debug)
    if not args.inline_images:
        out_html = split_out_pictures(out_html, dest)

    index_path = dest / "index.html"
    index_path.write_text(out_html, encoding="utf-8")
    (dest / ".nojekyll").write_text("", encoding="utf-8")  # skip Jekyll processing on GitHub Pages

    print(
        f"\nDone! {total_wav / 1e6:.1f} MB WAV -> {total_out / 1e6:.1f} MB {args.format}, "
        f"page {index_path.stat().st_size / 1e6:.1f} MB\n"
        f"Site ready in {dest}/index.html"
    )


if __name__ == "__main__":
    main()
