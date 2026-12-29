"""Tracking constants (legacy defaults; project.toml may override via settings)."""

RISE_CAP = 0.6       # flat-field units (frame median = 0.5); retune if lighting changes
WALL_WIDTH = 11.0    # px from the rising edge to the falling edge of one groove
RISE_SNAP_R = 5      # px, search radius for the starting position
RISE_TRACK_R = 3     # px, search radius from one row to the next
WIDTH_FAULT_PX = 3.5 # px, a width change this large means a wall was mistracked
WIDTH_STEP_PX = 1.5  # px, smaller width glitch, repaired if only one wall jumped (2.0 = more cautious)
SHAPE_HALF_WIDTHS = (3, 6, 10)  # px, patch half-widths used by match_shape
SHAPE_WEIGHT = 0.5  # share of the shape-matched track in the audio; the rest is the edge track
EDGE_STEP_MIN = 0.35   # outermost grooves: falling-edge step, as a share of the typical one, below which there is no groove
CONFLICT_PX = 5.0    # px, photos further apart than this cannot both be right
FALL_WIDE_R = 12     # px, first global pass: search band around each groove's home position
DEFAULT_HALF_SEP = 6 # px, minimum half-spacing (12 px total) prevents neighbor collapse
# Horizontal closing (7,1) on the capped image was tried for the two-stage tracker but
# empirically breaks both walls on outer (rise loop err 37 px, width median 31-67 px;
# capped pulse edges are ill-defined where land brightness ~= cap). Kept opt-in via --close-w 7.
CLOSE_W = 1          # px, horizontal closing width; 1 = disabled (see --close-w)
