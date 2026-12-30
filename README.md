# vinyl2audio

Optical vinyl groove tracking and audio decoding from overlapping DSLR/mirrorless macro photographs.

Turns a ring (or multiple overlapping rings) of raw `.ARW` photos into phase-aligned stereo/mono audio, QA repeatability metrics, panoramic disc renders, and a self-contained interactive HTML turntable report.

---

## Pipeline Overview

```text
raw .ARW frames
   │
   ▼
preprocess ──► linear Bayer green channel + unclipped flat-field
   │
   ▼
register   ──► SIFT center calibration + polar unwrap + multi-patch NCC
   │
   ▼
tilt       ──► global camera-tilt (g1, g2) & center fit on tracked grooves
   │
   ▼
refine     ──► groove-locked frame-to-frame & loop-closure registration
   │
   ▼
track      ──► dual-wall Viterbi DP + shape matching + multi-view fusion + LSAR repair
   │
   ▼
decode     ──► symmetric splice → (wow re-time) → diff → AR declick/decrackle → RIAA → denoise
   │
   ▼
join       ──► FFT cross-correlation layer fusion (optional drift correction)
   │
   ▼
report     ──► interactive HTML turntable, synced spectrograms, QA checks & spectrum charts
```

---

## Quick Start

```bash
# 1. Create a starter project.toml
vinyl2audio init my_record

# 2. Edit my_record/project.toml (layer frame ranges / photo globs, RPM, audio settings)

# 3. Run the full pipeline (hash-manifest skipping; reruns only changed/downstream stages)
vinyl2audio run my_record/project.toml

# 4. Verify artifacts and QA thresholds
vinyl2audio check my_record/project.toml

# 5. Rebuild the interactive HTML report (optional — `run` generates it automatically)
vinyl2audio report my_record/project.toml
```

Output lands in `output/`:
- `<layer>_full_falling.wav`, `<layer>_full_rising.wav`
- `<layer>_full_stereo.wav`, `<layer>_full_mono_avg.wav`
- `<layer>_full_mono_best.wav`, `<layer>_full_mono_best_nodenoise.wav`
- `joined_<layers>_full_<default_output>.wav`
- `report.html`

---

## All the Tricks Used to Get Clean Results

### 1. Imaging & Preprocessing (`imaging/`)
- **Linear, unflipped raw decode with AHD demosaic (`raw.py`):** Decodes `.ARW` files with `gamma=(1, 1)`, `no_auto_bright=True`, `output_bps=16`, `user_wb=[1, 1, 1, 1]`, and `user_flip=0` (ignores EXIF tags). Uses the **green channel** (2× Bayer site density) and **AHD demosaicing** instead of linear interpolation to avoid zipper artifacts on sharp groove walls.
- **Unclipped flat-field normalization (`raw.py`):** Divides by a heavily blurred background (`flatfield_sigma=140`, computed at 1/8× scale for speed) and scales the median to `0.5` with `flatfield_clip=None`. Leaving highlights unclipped prevents flat-topping peaks before sub-pixel parabolic fitting.
- **Zero-interpolation 90° rotation before polar unwrap (`unwrap.py`):** Rotates raw frames by exact integer `np.rot90(..., k=1)` before polar unwrapping into straight vertical grooves, avoiding double resampling. Border masks are eroded so Sobel gradients never blow up at frame edges.
- **Double-angle structure tensor (`unwrap.py`):** Estimates groove orientation over the full `[-90°, 90°]` range without opposite-polarity gradients canceling each other out.
- **Fundamental-pitch autocorrelation (`unwrap.py`):** Removes a 151-px horizontal baseline and chooses the *first* strong prominence peak (≥ 45% of max) so pitch estimation locks onto the fundamental spacing instead of a 2×/3× harmonic.

### 2. Geometry, Tilt Rectification & Registration (`registration/`)
- **Vertical high-pass modulation features (`features.py`):** Subtracts a vertical Gaussian blur (`blur_y=25/29`) to erase repeating straight groove stripes. Registration locks strictly onto **music wiggles, dust, and scratches**, never slipping by ±1 groove pitch.
- **Automatic multi-pose center calibration (`polar.py`):** Splits frames into camera-pose segments (angle jumps > `0.75°`), solves `(I − R) c = t` via SIFT + RANSAC partial affine for each pair's turntable center, shares the median `cx`, and fills any uncalibrated segment from its nearest calibrated neighbor.
- **Bidirectional multi-patch NCC consensus (`polar.py`, `refine.py`):** Matches patches both B → A and A → B, clusters inliers within `±22–24 px`, then refines inside the overlap at higher scale with 2D sub-pixel quadratic peak fitting.
- **Automatic capture-direction normalization (`polar.py`):** If the camera stepped toward `−Y`, reverses frame order so `+Y` always moves forward.
- **Global sensor-tilt fit + single-pass inverse unwrap (`tilt.py`, `unwrap.py`):** Fits global projective tilt `(g1, g2)` and per-segment centers on clean intra-segment tracked grooves using robust `soft_l1` least squares, then applies the **closed-form projective inverse directly inside `polar_unwrap_raw90`** — one cubic remap total, with an `assert_unrectified` guard against accidental double-rectification.
- **Groove-refined loop closure (`refine.py`):** Re-registers every adjacent frame pair *and* `last → first` directly on tracked grooves (~0.15 px precision), comparing `sum(dy)` against `2π · r_ref` and fitting orbit eccentricity residuals.

### 3. Groove Tracking & Sub-Pixel Extraction (`tracking/`)
- **Wall-specific highlight compression (`run.py`, `edges.py`):**
  - *Rising wall:* hard `cap` (default `0.6`) or smooth `tanh` compression turns each double-peaked groove into one solid pulse so the tracker cannot jump into the dark V-bottom.
  - *Falling wall:* `sqrt` (or `log2`) compression tames bright specular glints while keeping edges crisp.
- **Common-mode + two-pass Viterbi DP (`run.py`, `dp.py`, `_dp_viterbi.c`):**
  - A greedy row-by-row pass is used *only* to extract the **median common-mode drift** across all grooves, preventing any single damaged groove from drifting downstream frames.
  - Whole-frame Viterbi dynamic programming (implemented in a cache-friendly groove-major C kernel `_dp_viterbi.c` with NumPy fallback) optimizes every wall globally with non-crossing bounds (`half_sep`), sideways step penalties, and **groove-width constraints** when tracking the rising wall relative to the falling wall.
  - Final sub-pixel positions use a parabolic fit on the Sobel gradient at the DP-optimal column.
- **Direct-correlation sub-pixel lag refinement (`dsp_utils.py`):** Avoids the ~0.06 px parabolic peak bias on oversampled periodic signals by running coarse-to-fine direct correlation search (`0.1 → 0.01 px`).
- **Weak-groove rescue on frame 0 (`seeds.py`):** Unclipped specular spikes inflate `std(prof)` and can hide faint grooves. Re-detects peaks at a robust MAD-based threshold and rescues peaks *only* inside wide gaps (`> max(55, 1.6 × pitch)`), preserving the outer rim cut.
- **Multi-scale shape-profile matching (`shape.py`):** Optical glints are grainy, causing single edges to hop grain-to-grain. Builds a median brightness profile across `band=10` neighboring grooves at three patch half-widths `(3, 6, 10)` px, runs normalized cross-correlation + DP, and blends 50/50 with the edge track for audio readout (while edge tracks continue steering frame seeding).
- **Seam shift recovery & unrounded interpolation (`seeds.py`):** Detects and recovers if a frame locked onto groove `k ± 1/2`, and evaluates overlaps on the unrounded `y_grid − ty_eff` grid to eliminate `±0.5 px` rounding bias per seam.
- **Off-picture right-edge pruning (`offpicture.py`):** Masks out outermost grooves that leave the frame or lose their bright-to-dark edge step (`edge_step_min=0.35`) so the tracker never follows empty background noise.
- **Multi-view fusion with conflict arbitration (`fusion.py`):**
  - *Row quality weighting:* down-weights frame rows that are systematically noisier across all shots due to grazing lamp angle.
  - *Symmetric residual seam alignment:* splits overlap disagreements 50/50 between adjacent frames so seams lock without accumulating time-base drift.
  - *Winner-take-all arbitration:* where two photos disagree by `> 5 px`, averaging corrupts the signal — picks the single confident view that best continues the undisputed track.
  - *Robust reweighted average:* suppresses remaining outliers with `1 / (1 + ((x − ref) / 1.5)^4)` weights.
- **Width-fault blaming & LSAR wall repair (`repair.py`):** Real grooves cannot change width abruptly for a fraction of a millisecond. Flags implausible width excursions (`width_fault_px=3.5`, `width_step_px=1.5`), blames whichever wall jumped at the edges, rebuilds short runs with block-wise **Least-Squares Autoregressive (LSAR)** interpolation, and reconstructs a single failed wall from the good opposite wall to preserve true modulation.
- **Strict loop validation (`loop.py`, `run.py`):** Fits groove advance `dk` and linear `lag(k) = a + b·k` against registration `v_tx`. Refuses to silently write bad stereo if the rising wall fails `dk` agreement, overlap (`< 800` rows), or physical width (`[7, 20]` px) — falls back loudly to mono instead.

### 4. Audio Decoding, Restoration & Joining (`audio/`)
- **Zero-phase-shift symmetric spiral splicing (`splice.py`):** Joins consecutive turns with DC-matched raised-cosine cross-fades centered strictly symmetrically around the aligned `lag(k)` anchor. Raises an error instead of silently dropping interior turns.
- **Off-centre wow correction (`wow.py`, opt-in via `correct_wow = true`):** Measures the once-per-turn speed swing from the **local slope** of tracked walls across 36 angular windows using Huber IRLS (immune to constant frame offsets, seams, and damage), then cubically re-times samples to equal time steps (following Fadeyev & Haber 2003).
- **Playback-order 5-point differentiation (`filters.py`):** Reverses the signal into playback order *before* applying the causal RIAA filter, and differentiates with the 5-point stencil `(x[n−2] − 8x[n−1] + 8x[n+1] − x[n+2]) / 12` for far flatter high-frequency response than `np.gradient`.
- **Two-pass bidirectional cluster-aware AR declick & decrackle (`declick.py`):**
  - Flags a click only when **both forward and backward** AR prediction errors exceed `k` robust sigmas (`1.4826 × MAD`), sharply localizing the defect instead of smearing over the model order.
  - Refits the AR model on the cleaned block on pass 2 so clicks don't corrupt the predictor.
  - Optional `declick_near_k` lowers the detection threshold within `declick_near_ms` of detected damage (scratches and dirt come in clusters).
  - Follows up with a tighter `decrackle` pass restricted to very short runs (`max_run=8`).
  - Reconstructs flagged runs with LSAR interpolation and skips runs exceeding `max_run` rather than fabricating long stretches.
- **Exact rational polyphase resampling (`filters.py`):** Uses `Fraction(fs_out / fs_in).limit_denominator(4000)` with `resample_poly` for accuracy to a few tens of ppm.
- **Adaptive MMSE log-spectral-amplitude denoiser (`denoise.py`):** Follows the change in surface noise from outer to inner grooves using a running 10th-percentile PSD estimate over ~6 s (or an explicit silent noise profile), decision-directed SNR smoothing, and a configurable gain floor (`denoise_db`).
- **Per-bin inverse-noise-variance mono mix (`stereo.py`):** `best_mono` weights each STFT time-frequency bin by `nr / (nl + nr)` (clamped to `[0.08, 0.92]`) so whichever groove wall is cleaner at that instant and pitch dominates.
- **Low-side narrowing & click-proof normalization (`stereo.py`):** High-passes vertical (`L − R`) rumble below `150 Hz`, and normalizes to the **99.99th percentile** with soft `tanh` limiting so a single stray click never crushes the track volume.
- **FFT cross-correlation layer joining (`join.py`):** Aligns overlapping rings with peak-uniqueness validation, optional linear speed-drift resampling (`--fix-drift`), gain matching, and either raised-cosine cross-fade or 50/50 overlap averaging (+3 dB noise reduction).
- **Optional restoration extras:**
  - `nn-denoise` (`audio/nn_denoise.py`): Moliner & Välimäki two-stage U-Net denoiser (external weights) with adjustable `--reduce-db` blend.
  - `match-eq` (`audio/match_eq.py`): Stockham long-term third-octave spectrum matching via linear-phase 8191-tap FIR (preserves RMS level).

### 5. QA, Reproducibility & Diagnostics (`pipeline.py`, `qa/`, `viz/`)
- **Content-addressed stage manifests (`pipeline.py`):** Hashes each stage's code files, inputs, and settings; skips unchanged stages and cascades invalidation per-layer automatically.
- **Unbiased single-view repeatability SNR (`qa/metrics.py`):** Computes real cross-spectrum `Re(P_ab) / sqrt(P_aa · P_bb)` across independent overlapping photos to measure true tracking SNR by frequency band, alongside frame-rate hum tone checks (`n_frames × RPM / 60` Hz).
- **Panoramic disc renderer (`viz/disc.py`):** Removes repeating intra-frame grazing-angle lamp spokes in log space, applies damped overlap exposure matching, 16-sector eccentricity warp refinement, 2-band Laplacian blending, linear-light `INTER_AREA` downsampling, and `asinh` vinyl tone mapping.
- **Visual debugging suite (`viz/dashboard.py`):** Generates seam/drift/width/loop dashboards, full-revolution `(groove × angle)` roughness heatmaps, zoomed pixel-level wall cross-sections, overlap green/magenta checks, and audio-linked image strips (`at-time --find-worst`).
- **Interactive HTML turntable report (`viz/report.py`, `viz/page.py`, `viz/stats.py`):** Follows exact tracked `(r, turn)` coordinates with click-to-drop needle, hover groove ring, 4× magnifier lens, pinned mini-controls, A/B (`B`) and `1–9` instant version switching, real stereo L/R groove scope, synced spectrograms with hover time/kHz readouts, HP/LP cutoff markers, and diagnostics.

---

## Optional Helpers

### Composite a real overhead disc photo behind high-res scans
`prepare_disc_photo.py` removes perspective tilt using the exact projective vanishing line (`l = Q @ c` from the outer rim ellipse and center spindle hole), masks the outer rim and spindle hole to `#0b0b0c`, and composites the high-resolution `viz.disc combine` scans on top so missing regions (label, serrated ring, run-out, radial gaps) are filled seamlessly while keeping `layers` warp metadata intact:

```bash
# Back up original viz.disc combine output first
mv output/combined_disc_blend.png output/combined_disc_scan.png
mv output/combined_disc_blend.json output/combined_disc_scan.json

# Rectify & composite
python prepare_disc_photo.py disc_photo.jpg --scan output/combined_disc_scan.png --project project.toml
vinyl2audio report project.toml
```

Key flags: `--rotate-deg`, `--outer-groove-frac`, `--photo-scale`, `--hole-pad-px`, `--feather-px`.

### Export for public hosting (GitHub Pages / GitLab Pages)
`export_site.py` converts referenced `.wav` files to compact `.opus` via `ffmpeg`, moves the pictures into `docs/img/` so the page loads quickly, and copies the full-size debug pictures into `docs/debug/`:

```bash
python export_site.py --report output/report.html --dest docs
python -m http.server -d docs 8000   # quick look locally (seeking in audio needs a server with Range support)
```

Options: `--format m4a` (AAC, for Apple devices older than Safari 18.4), `--no-copy-debug` (do not publish the full-size pictures), `--inline-images` (keep everything in `index.html`).

Set the page heading with `title = "..."` at the top of `project.toml`.

---

## Common Commands

| Task | Command |
| :--- | :--- |
| Run full pipeline | `vinyl2audio run project.toml` |
| Run a single stage | `vinyl2audio track project.toml --layer outer` |
| Check artifacts & QA | `vinyl2audio check project.toml` |
| Build visual dashboard | `python -m vinyl2audio.viz.dashboard all --project project.toml --layer outer` |
| Stitch panoramic disc | `python -m vinyl2audio.viz.disc combine --project project.toml` |
| Rebuild HTML report | `vinyl2audio report project.toml` |
| Neural denoise (optional) | `vinyl2audio nn-denoise project.toml --model /path/to/model` |
| Match EQ (optional) | `vinyl2audio match-eq project.toml --reference ref.flac` |

---

## References
- Fadeyev, V. & Haber, C. (2003). *Reconstruction of Mechanically Recorded Sound by Image Processing.* (Off-centre speed-swing model)
- Moliner, E. & Välimäki, V. (2022). *A Two-Stage U-Net for High-Fidelity Denoising of Historical Recordings.* ICASSP 2022, arXiv:2202.08702. (`nn-denoise`)
- Moliner, E. et al. (2024). *BABE-2.* arXiv:2403.18636. (Stockham long-term average spectrum EQ used in `match-eq`)
