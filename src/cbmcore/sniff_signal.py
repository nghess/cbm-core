"""The raw sniff (thermistor) signal and its per-sniff quality: how cleanly each sniff shows.

Moved here from cbm-qc's qc/sniff_quality.py on Dec 17, 2026 (unchanged), so that cbm-qc (sniff quality, its notebook 7)
and cbm-sniff (sniff_lfp.py, the sniff-and-LFP example) read the signal and pick clean sniffs with one copy and neither
imports the other. cbm-qc keeps the session summaries, windows, grades and noise injection built on these.

Everything is measured from preprocessed/<mouse>/<session>/sniff.npy (30 kHz) alone, averaged to 1 kHz (sample i covers
i to i+1 ms of the spike clock), over the behavior only (first to last events.csv frame; the whole recording when there is
no events.csv). It uses no spikes, LFP or epochs.

Candidate sniffs come from cbm-sniff's rule (make_sniff_params.py), with a lower prominence so that borderline peaks can
be counted. They measure how well that detector can work; the sniffs analyses use are still cbm-sniff's
(cbmcore.sniff reads them):

  - the signal is smoothed (SMOOTH_MS, quadratic Savitzky-Golay, the same as cbm-sniff's) and divided by its SD over SD_S
  - peaks with a prominence of at least PROM_MIN SD, at least MIN_DIST_MS apart (the tallest first), are candidates;
    those of at least PROM SD (cbm-sniff's 0.5) are sniffs, and a sniff runs from one to the next

sniff_table gives, per sniff: amplitude (the mean of the two peaks minus the trough between them), noise (RMS of the
40-150 Hz band, 60 and 120 Hz notched, over the second around the sniff), snr, shape_r (correlation of the sniff's
waveform, warped to N_PHASE points, with the median waveform of the other-parity sniffs of similar duration), clipped and
plausible (a rate within RATE_RANGE and no clipped or flat sample).
"""
import numpy as np
import pandas as pd

FS, RAW_FS = 1000, 30000
SMOOTH_MS = 25
SD_S = 4
PROM_MIN, PROM = 0.25, 0.5
MIN_DIST_MS = 50
RATE_RANGE = (0.5, 17)       # sniffs/sec, as cbm-sniff rejects
NOISE_BAND = (40, 150)
SNIFF_BAND = (1, 14)
FLAT_MS = 10
N_PHASE = 40


def _band(x, lo_hi, order=3):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(order, lo_hi, 'bandpass', fs=FS, output='sos'), x)


def _notch(x, f0):
    from scipy.signal import filtfilt, iirnotch
    b, a = iirnotch(f0, 30, fs=FS)
    return filtfilt(b, a, x)


def _smooth(x, n):
    return np.convolve(x, np.ones(n) / n, mode='same')


def _savgol(x, n=SMOOTH_MS):
    """Quadratic Savitzky-Golay smoothing (scipy's savgol_filter crashes the sldata env). Edges repeat the end values."""
    t = np.arange(n) - n // 2
    kernel = np.linalg.pinv(np.vander(t, 3))[2]     # weights of the fitted value at t = 0
    return np.convolve(np.pad(x, n // 2, mode='edge'), kernel[::-1], mode='valid')


def load_signal(sess):
    """(x, clipped): the sniff signal at 1 kHz, and per 1 ms bin the share of its raw samples that are clipped or flat;
    None without sniff.npy."""
    f = sess.preprocessed_dir / 'sniff.npy'
    if not f.exists() or np.load(f, mmap_mode='r').size == 0:
        return None
    raw = np.load(f)
    k = RAW_FS // FS
    n = len(raw) // k
    raw = raw[:n * k]
    bad = np.abs(raw.astype(np.int32)) >= 32767
    run = np.flatnonzero(np.diff(raw) != 0) + 1                    # starts of runs of one value
    starts, ends = np.r_[0, run], np.r_[run, len(raw)]
    long = np.flatnonzero(ends - starts >= FLAT_MS * k)
    for a, b in zip(starts[long], ends[long]):
        bad[a:b] = True
    return raw.reshape(n, k).mean(1), bad.reshape(n, k).mean(1)


def behavior_span(sess, n):
    """(first, last) ms of the behavior (events.csv), or (0, n)."""
    if not sess.events_file.exists():
        return 0, n
    ev = pd.read_csv(sess.events_file, usecols=lambda c: c == 'timestamp_ms')
    if 'timestamp_ms' not in ev or ev['timestamp_ms'].notna().sum() == 0:
        return 0, n
    t = ev['timestamp_ms'].to_numpy(float)
    return max(0, int(np.nanmin(t))), min(n, int(np.nanmax(t)))


def candidates(x):
    """(peaks, prominence): candidate sniff onsets (thermistor maxima), samples, and their prominence in SD."""
    from scipy.signal import find_peaks
    z = _savgol(x)
    sd = np.sqrt(np.maximum(_smooth(z ** 2, SD_S * FS) - _smooth(z, SD_S * FS) ** 2, 1e-9))
    z = z / sd
    pk, props = find_peaks(z, prominence=PROM_MIN, wlen=SD_S * FS)
    prom = props['prominences']
    keep = np.ones(len(pk), bool)
    for i in np.argsort(-z[pk], kind='stable'):               # tallest first; drop its close neighbors
        if keep[i]:
            j = i - 1
            while j >= 0 and pk[i] - pk[j] < MIN_DIST_MS:
                keep[j] = False
                j -= 1
            j = i + 1
            while j < len(pk) and pk[j] - pk[i] < MIN_DIST_MS:
                keep[j] = False
                j += 1
    return pk[keep], prom[keep]


def _warp(x, pk):
    """Each sniff (pk[i] to pk[i+1]) resampled to N_PHASE points."""
    a, b = pk[:-1], pk[1:]
    t = a[:, None] + (b - a)[:, None] * np.linspace(0, 1, N_PHASE)
    return np.interp(t, np.arange(len(x)), x)


def _shape_r(waves, dur, n_bins=4):
    """Correlation of each sniff's waveform with the median waveform of the other-parity sniffs of similar duration."""
    out = np.full(len(waves), np.nan)
    z = waves - waves.mean(1, keepdims=True)
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
    bins = np.digitize(dur, np.quantile(dur, np.linspace(0, 1, n_bins + 1)[1:-1]))
    parity = np.arange(len(waves)) % 2
    for b in range(n_bins):
        for p in (0, 1):
            m, o = (bins == b) & (parity == p), (bins == b) & (parity != p)
            if o.sum() < 5:
                continue
            t = np.median(z[o], axis=0)
            out[m] = z[m] @ ((t - t.mean()) / np.linalg.norm(t - t.mean()))
    return out


def sniff_table(sess):
    """(sniffs, cand, per_ms): one row per sniff (start_ms, dur_ms, amp, noise, snr, shape_r, clipped, plausible); one row
    per candidate (ms, prominence); and per-ms envelope and clipped share over the behavior. None without sniff.npy."""
    got = load_signal(sess)
    if got is None:
        return None
    x, clipped = got
    lo, hi = behavior_span(sess, len(x))
    if hi - lo < 60 * FS:
        raise ValueError(f'sniff recording covers {max(0, hi - lo) / FS:.0f} s of the behavior (it is {len(x) / FS:.0f} s long)')
    x, clipped = x[lo:hi], clipped[lo:hi]
    pk, prom = candidates(x)
    sm = _savgol(x)
    noise = _notch(_notch(_band(x, NOISE_BAND), 60), 120)
    rms = np.sqrt(np.maximum(_smooth(noise ** 2, FS), 0))
    s = pk[prom >= PROM]
    trough = np.array([sm[a:b].min() for a, b in zip(s[:-1], s[1:])])
    amp = (sm[s[:-1]] + sm[s[1:]]) / 2 - trough
    dur = np.diff(s)
    rate = FS / dur
    clip_sniff = np.array([clipped[a:b].max() for a, b in zip(s[:-1], s[1:])])
    ok = (rate >= RATE_RANGE[0]) & (rate <= RATE_RANGE[1]) & (clip_sniff == 0)
    mid = ((s[:-1] + s[1:]) / 2).astype(int)
    shape = np.full(len(dur), np.nan)
    shape[ok] = _shape_r(_warp(sm, s)[ok], dur[ok]) if ok.sum() > 50 else np.nan
    sniffs = pd.DataFrame(dict(start_ms=s[:-1] + lo, dur_ms=dur, rate=rate, amp=amp, noise=rms[mid], snr=amp / rms[mid],
                               shape_r=shape, clipped=clip_sniff, plausible=ok))
    from scipy.fft import next_fast_len
    from scipy.signal import hilbert
    b = _band(x, SNIFF_BAND)
    env = _smooth(np.abs(hilbert(b, N=next_fast_len(len(b)))[:len(b)]), FS)
    return sniffs, pd.DataFrame(dict(ms=pk + lo, prominence=prom)), dict(env=env, clipped=clipped, lo=lo)
