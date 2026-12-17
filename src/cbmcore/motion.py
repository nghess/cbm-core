"""How fast and which way the mouse moves: the body centroid's velocity, and the speed that makes a frame *moving*.

The cbm rule (d:/code/CLAUDE.md, decided Dec 14, 2026; 3 cm/s before): analyses that keep only moving frames use a body
centroid speed of at least MIN_SPEED. The centroid is Gaussian-smoothed over SMOOTH_FRAMES frames (~0.1 s) within runs
without a frame gap over MAX_GAP_MS, then differentiated. The centroid, not the nose, because the nose scans from side
to side while the body moves.

One copy since Dec 16, 2026: cbm-sr's and cbm-direction's data.velocity and cbm-ssi's ssi.speed were the same code.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import arena

POINT = 'centroid'   # the SLEAP point velocity is taken from (events.xy(POINT))
MIN_SPEED = 2.0      # cm/s: a frame at or above this is moving
SMOOTH_FRAMES = 3    # Gaussian sd in frames (~0.1 s) on the point before its velocity
MAX_GAP_MS = 100.0   # a longer frame gap breaks a run


def velocity(t_ms, x, y, smooth_frames=SMOOTH_FRAMES, max_gap_ms=MAX_GAP_MS):
    """(vx, vy) in cm/s of a tracked point (px), smoothed with a Gaussian of smooth_frames frames within runs without a
    gap longer than max_gap_ms. A run of one frame gets NaN."""
    t = np.asarray(t_ms, float) / 1000.0
    run = np.r_[0, np.cumsum(np.diff(t_ms) > max_gap_ms)]
    vx, vy = np.full(len(t), np.nan), np.full(len(t), np.nan)
    for r in np.unique(run):
        i = np.flatnonzero(run == r)
        if len(i) < 2:
            continue
        sx = gaussian_filter1d(np.asarray(x, float)[i], smooth_frames)
        sy = gaussian_filter1d(np.asarray(y, float)[i], smooth_frames)
        vx[i], vy[i] = np.gradient(sx, t[i]), np.gradient(sy, t[i])
    return vx / arena.PX_PER_CM, vy / arena.PX_PER_CM


def speed(t_ms, x, y, smooth_frames=SMOOTH_FRAMES, max_gap_ms=MAX_GAP_MS):
    """Speed (cm/s) of a tracked point: the length of velocity()."""
    return np.hypot(*velocity(t_ms, x, y, smooth_frames, max_gap_ms))


def moving(t_ms, x, y, min_speed=MIN_SPEED):
    """Bool per frame: speed >= min_speed (NaN speed is not moving)."""
    return np.nan_to_num(speed(t_ms, x, y)) >= min_speed
