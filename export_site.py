"""Export vinyl2audio's report.html + Opus audio into a static folder for GitHub/GitLab Pages."""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import unquote

_AUDIO_URL_RE = re.compile(
    r"""(?P<prefix>(?:src\s*=\s*['"]|"url"\s*:\s*"))(?P<url>[^'"]+?\.wav)(?P<suffix>['"])""",
    re.IGNORECASE,
)
_DEBUG_HREF_RE = re.compile(
    r"""href='(?P<url>\.\./[^']+\.png)'""",
    re.IGNORECASE,
)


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


def _encode_opus(src: Path, dst: Path, stereo_kbps: int, mono_kbps: int, force: bool) -> None:
    if dst.is_file() and not force and dst.stat().st_mtime >= src.stat().st_mtime:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    ch = _channels(src)
    kbps = stereo_kbps if ch >= 2 else mono_kbps
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src),
            "-c:a", "libopus",
            "-b:a", f"{kbps}k",
            "-vbr", "on",
            "-application", "audio",
            str(dst),
        ],
        check=True,
    )
    print(
        f"  {src.name} -> {dst.name} ({ch}ch, {kbps} kbps): "
        f"{src.stat().st_size / 1e6:.1f} MB -> {dst.stat().st_size / 1e6:.1f} MB"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Package report.html with Opus audio for static hosting.")
    p.add_argument("--report", type=Path, default=Path("output/report.html"),
                   help="Path to report.html (default: output/report.html)")
    p.add_argument("--dest", type=Path, default=Path("docs"),
                   help="Output folder (use 'docs' for GitHub Pages, 'public' for GitLab Pages)")
    p.add_argument("--stereo-kbps", type=int, default=128, help="Opus bitrate for stereo files")
    p.add_argument("--mono-kbps", type=int, default=96, help="Opus bitrate for mono files")
    p.add_argument("--copy-debug", action="store_true",
                   help="Also copy linked full-size debug PNGs into <dest>/debug/")
    p.add_argument("--force", action="store_true", help="Re-encode even if .opus is newer than .wav")
    args = p.parse_args()

    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found on PATH; install ffmpeg first.")
    if not args.report.is_file():
        raise SystemExit(f"Missing report: {args.report}")

    src_dir = args.report.parent
    dest = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    html_text = args.report.read_text(encoding="utf-8")

    # Collect unique referenced .wav URLs (skips stale/unreferenced WAVs)
    seen: dict[str, Path] = {}
    for m in _AUDIO_URL_RE.finditer(html_text):
        url = m.group("url")
        if url not in seen:
            seen[url] = (src_dir / unquote(url)).resolve()

    if not seen:
        raise SystemExit("No .wav links found in report.html.")

    print(f"Converting {len(seen)} audio file(s) to Opus in {dest}/ ...")
    total_wav = 0
    total_opus = 0
    for url, wav_path in seen.items():
        if not wav_path.is_file():
            raise SystemExit(f"Referenced WAV missing: {wav_path}")
        rel_opus = Path(unquote(url)).with_suffix(".opus")
        opus_path = dest / rel_opus
        _encode_opus(wav_path, opus_path, args.stereo_kbps, args.mono_kbps, args.force)
        total_wav += wav_path.stat().st_size
        total_opus += opus_path.stat().st_size

    # Rewrite only audio URLs inside src=... and "url": "..."
    def _swap_audio(m: re.Match[str]) -> str:
        new_url = re.sub(r"\.wav$", ".opus", m.group("url"), flags=re.IGNORECASE)
        return f"{m.group('prefix')}{new_url}{m.group('suffix')}"

    out_html = _AUDIO_URL_RE.sub(_swap_audio, html_text)

    # Optionally copy linked ../debug/*.png files so full-size click links don't 404
    if args.copy_debug:
        def _copy_png(m: re.Match[str]) -> str:
            rel = unquote(m.group("url"))
            src_png = (src_dir / rel).resolve()
            if not src_png.is_file():
                return m.group(0)
            rel_dst = Path("debug") / src_png.name
            dst_png = dest / rel_dst
            dst_png.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_png, dst_png)
            return f"href='{rel_dst.as_posix()}'"

        out_html = _DEBUG_HREF_RE.sub(_copy_png, out_html)

    index_path = dest / "index.html"
    index_path.write_text(out_html, encoding="utf-8")
    (dest / ".nojekyll").write_text("", encoding="utf-8")  # skip Jekyll processing on GitHub Pages

    print(
        f"\nDone! {total_wav / 1e6:.1f} MB WAV -> {total_opus / 1e6:.1f} MB Opus\n"
        f"Site ready in {dest}/index.html"
    )


if __name__ == "__main__":
    main()
