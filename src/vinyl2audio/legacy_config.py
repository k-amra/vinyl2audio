"""Legacy flat config values (formerly repo-root ``config.py``).

Moved into the package in Phase 4 so the moved stage scripts keep working
unchanged; the CLI/pipeline override these attributes from ``project.toml``
at stage entry. Core package modules (tracking/audio) do not import this.
"""
from pathlib import Path

RAW_DIR = Path("scan")
CACHE_DIR = Path("cache")
DEBUG_DIR = Path("debug")
OUT_DIR = Path("output")

# Inclusive numeric ranges matching DSC0XXXX.ARW
LAYERS = {
    "outer": (6229, 6271),
    "middle": (6272, 6309),
}

# Playback parameters
RPM = 45.0               # 7-inch stereo single
OUTPUT_SR = 48_000
LOWPASS_HZ = 5_500.0     # raise only while Phase 0 repeatability shows signal > noise
HIGHPASS_HZ = 40.0       # above the 32.25 Hz frame-rate fundamental (was 30.0)
DECLICK_K = 8.0

# Preprocessing
USE_CHANNEL = "green"    # "green" (2x Bayer sites) or "luma"
FLATFIELD_SIGMA = 140.0
FLATFIELD_CLIP = None    # unclipped avoids flat-topping peaks before sub-pixel parabolic fit
DEMOSAIC = "ahd"         # "ahd" avoids linear-interpolation zipper noise on sharp walls

# Registration
REG_SCALE = 0.25

# Groove tracking
SEARCH_RADIUS_FRAC = 0.45
MIN_PEAK_DIST_FRAC = 0.45
