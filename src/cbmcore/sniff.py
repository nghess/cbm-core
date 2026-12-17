"""Sniff rate per video frame, from the inhalations cbm-sniff detects.

cbm-sniff detects the sniffs (sniff detection stays there); this reads its output and puts it on the video frames, the
one way every project does (Dec 16, 2026: cbm-sr's covar.py and cbm-direction's data.py had the same code).

Inhalation onsets are on the ephys clock: cbm-sniff's MATLAB `output/sniff/<mouse>/<session>/sniff_params.mat`, or where
there is none (cbm-vision) its Python port's `output/sniff_py/<mouse>/<session>/sniff_params.npy`. Column 0 is the
inhalation time (ms), and column 2 == 0 marks a rejected inhalation.

A frame's rate is the time-weighted mean of 1 / (inhalation interval) over the frame's window of nearest-frame assignment
(place.frame_edges), from intervals between two good inhalations implying a rate inside SNIFF_HZ; NaN where such intervals
cover less than MIN_SNIFF_COVER of the window.
"""
import numpy as np

from . import paths
from .place import frame_edges

SNIFF_HZ = (1.0, 20.0)   # sniffs/sec: intervals implying a rate outside this are missing
MIN_SNIFF_COVER = 0.5    # share of a frame's window that valid intervals must cover


def sniff_file(sess):
    """cbm-sniff's MATLAB sniff_params.mat, else its Python port's sniff_params.npy (the only one for cbm-vision)."""
    mat = sess.exp_dir / paths.OUTPUT / 'sniff' / sess.mouse / sess.session / 'sniff_params.mat'
    return mat if mat.exists() else sess.exp_dir / paths.OUTPUT / 'sniff_py' / sess.mouse / sess.session / 'sniff_params.npy'


def has_sniff(sess):
    return sniff_file(sess).exists()


def load_inhalations(sess):
    """(inhalation onsets in ms on the ephys clock, good flag of each)."""
    f = sniff_file(sess)
    if f.suffix == '.mat':
        import scipy.io
        p = scipy.io.loadmat(f)['sniff_params']
    else:
        p = np.load(f)
    return p[:, 0].astype(float), p[:, 2] != 0


def rate_per_frame(i_ms, good, t_ms, hz_range=SNIFF_HZ, min_cover=MIN_SNIFF_COVER):
    """Sniff rate (sniffs/sec) per frame from inhalation onsets i_ms and their good flags (module docstring)."""
    i_ms, good, t_ms = np.asarray(i_ms, float), np.asarray(good, bool), np.asarray(t_ms, float)
    dur = np.diff(i_ms)
    with np.errstate(divide='ignore'):
        hz = 1000.0 / dur
    ok = good[:-1] & good[1:] & (hz >= hz_range[0]) & (hz <= hz_range[1])
    edges = frame_edges(t_ms)
    cum_cover = np.r_[0.0, np.cumsum(np.where(ok, dur, 0.0))]          # integrals over time are piecewise linear
    cum_hz = np.r_[0.0, np.cumsum(np.where(ok, hz * dur, 0.0))]
    cover = np.diff(np.interp(edges, i_ms, cum_cover))
    area = np.diff(np.interp(edges, i_ms, cum_hz))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(cover >= min_cover * np.diff(edges), area / cover, np.nan)


def inhalations_per_frame(i_ms, good, t_ms):
    """Number of good inhalation onsets whose nearest frame is each frame (place.frame_edges windows)."""
    i_ms = np.asarray(i_ms, float)[np.asarray(good, bool)]
    edges = frame_edges(t_ms)
    k = np.searchsorted(edges, i_ms, side='right') - 1
    return np.bincount(k[(k >= 0) & (k < len(t_ms))], minlength=len(t_ms))
