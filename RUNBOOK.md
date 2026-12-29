# Runbook — vinyl2audio pipeline

All commands run through the installed `vinyl2audio` CLI (editable install:
`uv pip install -e ".[dev]"`). Configuration lives in `project.toml` at the
repo root; directory settings resolve relative to that file, not the CWD.

## Full pipeline (golden reproduction)

```bash
# Full run: preprocess -> register -> tilt -> refine -> track -> decode per layer.
# Repeat runs skip stages whose manifest (code hash + input hashes + settings
# + output checksums) is still fresh. NOTE: `join` is disabled in project.toml
# for this record — outer and middle do not overlap (no bridge ring,
# measured ncc=+0.038), so there is nothing to join.
vinyl2audio run project.toml
vinyl2audio check project.toml     # verify stage artifacts exist

# Regenerate WAVs from existing full_matrix.npz (fast, no re-tracking):
vinyl2audio decode project.toml --layer outer
vinyl2audio decode project.toml --layer middle
```

## Stage-by-stage equivalents

```bash
vinyl2audio preprocess project.toml   # ARW -> cache/{layer}/frames/*.npy + meta.json
vinyl2audio register project.toml     # polar registration -> registration.json
vinyl2audio tilt project.toml         # tilt/center fit -> fitted_geom_fixcy.json (fix_cy)
vinyl2audio refine project.toml       # groove-refined registration -> registration_global.json (always written)
vinyl2audio track project.toml        # DP tracking -> full_matrix.npz + tracking_report.json
vinyl2audio decode project.toml       # audio decode -> output/{layer}_full_*.wav
vinyl2audio join project.toml         # fused layers (fails loudly here: no overlap; see [join] in project.toml)
vinyl2audio view project.toml [--disc]  # list debug overlays / disc mosaics
vinyl2audio init <dir>                # starter project.toml for a new record
```

Useful flags: `run --layer NAME`, `run --from STAGE`, `run --force`,
`--verbose` (DEBUG logging + tracebacks) on any command.

## Golden comparison

```bash
python tests/golden/compare.py ../vinyl_golden/outer/full_matrix.npz cache/outer/full_matrix.npz
python tests/golden/compare.py ../vinyl_golden/audio/outer_full_mono_best.wav output/outer_full_mono_best.wav --atol 1e-6
# (same with middle; add --ignore-key format_version when comparing v1 matrices)
```

## Notes

- There is **no silent fallback** from `registration_global.json` to the
  unrefined `registration.json`: tracking requires the refined file and fails
  with "run `vinyl2audio refine ...` first" if it is missing.
- Do NOT re-run `tilt` on a `registration.json` that was already rectified
  (e.g. via a centers-json registration): the tilt stage raises instead of
  double-rectifying.
- Manifests live in `cache/{layer}/manifests/{stage}.json`; a stage reruns
  only when its own code, settings, or inputs changed (plus downstream stages
  of that layer). Pre-existing outputs without manifests are never falsified —
  standalone stage commands simply execute.
- `full_matrix.npz` does not depend on `--declick-k`-equivalent audio
  settings; only the WAVs do (`project.toml [audio] declick_k`, code default 8.0).
