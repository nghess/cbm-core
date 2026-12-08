"""The headstage's high-pass filters, and undoing their phase lead in the LFP (decided Dec 7, 2026).

Every amplifier channel of the Intan RHD2000 headstage passes two first-order high-pass filters before it is
digitized:

- the analog lower bandwidth fL: "The lower end of the pass band has a 1st-order high-pass filter characteristic
  at the 3-dB frequency fL" (RHD2000 datasheet, "Amplifier Bandwidth");
- the DSP offset-removal filter: "single-pole high-pass filters on each sampled amplifier channel ... the
  magnitude and phase characteristics of this filter are similar to those of an analog high-pass filter
  implemented with a capacitor and resistor" (datasheet, "DSP High-Pass Filter for Offset Removal").

Open Ephys stores both in each recording's settings.xml (settings_<n>.xml when a folder holds a later experiment
<n>: 3 of 155 cbm-odor folders): LowCut (fL) and DSPCutoffFreq, with DSPOffset="1" when the DSP filter is on. In
cbm-odor fL is 2.17-2.50 Hz and the DSP cutoff 0.146 Hz, on, in every session (Dec 2026).

A first-order high-pass H(f) = (i f/fc) / (1 + i f/fc) advances each frequency by arctan(fc / f), so the recorded
LFP leads the true one: by 52-56 deg at 2 Hz (72-77 ms), 31-34 deg at 4 Hz (21-24 ms) and 16-18 deg at 8 Hz
(6 ms), keeping 63-68%, 85-88% and 95-97% of the amplitude (both filters, cbm-odor's range of fL). Every amplifier
channel of a session has the same filters, so relations between LFP channels (coherence, lags between regions)
are unchanged. What changes is the LFP against signals that bypass the amplifier: spike times (300 Hz and up,
where the lead is nil) and the sniff sensor (a board ADC input, the last channel of continuous.dat).

correct_phase removes the lead in the frequency domain and leaves the amplitude alone (phase only, the user's
decision of Dec 7, 2026). A full inverse would multiply each frequency by |1/H|: 2.4 at 1 Hz, 22 at 0.1 Hz and
without bound toward 0 Hz, which raises drift and movement artefacts. Phase only restores timing exactly; power
below ~4 Hz stays 12-37% low, by nearly the same factor in every session and condition. Below FADE_HZ the
correction fades out (full above 0.5 Hz, none below 0.1 Hz): there the lead nears 180 deg and undoing it would
turn slow drift over; no cbm analysis uses the LFP below 1 Hz (Dec 2026). The LFP files on disk are left as they
are: readers correct on load (`corrected`).

References: Yael, Vecht & Bar-Gad (2018), Filter-based phase shifts distort neuronal timing information, eNeuro
5(2):ENEURO.0261-17.2018; de Cheveigne & Nelken (2019), Filters: when, why, and how (not) to use them, Neuron
102:280-293; Intan Technologies, RHD2000 Series Digital Electrophysiology Interface Chips, datasheet (updated
Dec 8, 2023). Also in the wiki: decisions/dec-2026-12-07-lfp-phase-correction.
"""
import re
from pathlib import Path

import numpy as np

SETTINGS = 'settings.xml'
LFP_FS = 1000.0  # Hz, <region>_lfp.npy (cbm-sniff make_hc_lfp.py)
PAD_S = 5.0      # s of mirrored signal at each end: the 0.146 Hz pole's correction has a ~1 s time constant
FADE_HZ = (0.1, 0.5)  # the correction rises from none to full over this range (raised cosine)


def settings_files(sess):
    """A session's Open Ephys settings files (<experiment>/open-ephys/<prefix>_<mouse>_<date>_<session>/Record
    Node*/settings.xml, or settings_<n>.xml for a later experiment in the same folder), settings.xml first."""
    folder = Path(sess.exp_dir) / 'open-ephys'
    pattern = f'*_{sess.mouse}_*_{sess.session}/Record Node*/'
    return sorted(folder.glob(pattern + SETTINGS)) + sorted(folder.glob(pattern + 'settings_*.xml'))


def settings_file(sess):
    """The first of a session's settings files (settings_files), or None."""
    hits = settings_files(sess)
    return hits[0] if hits else None


def headstage_cutoffs(sess=None, settings=None):
    """Cutoffs (Hz) of the headstage's first-order high-passes: (fL,) or (fL, DSP cutoff) when DSP offset removal
    was on. From `settings` (a settings.xml path) or else the session's own files, which must agree."""
    if settings is None:
        files = settings_files(sess)
        if not files:
            raise FileNotFoundError(f'no Open Ephys settings.xml for {sess}')
        found = {headstage_cutoffs(settings=f) for f in files}
        if len(found) > 1:
            raise ValueError(f'{sess}: its settings files disagree on the cutoffs: {sorted(found)}')
        return found.pop()
    f = Path(settings)
    if not f.exists():
        raise FileNotFoundError(f)
    text = f.read_text(encoding='utf-8', errors='ignore')

    def values(key):
        return {m for m in re.findall(rf'\b{key}="([^"]*)"', text)}

    low = values('LowCut')
    if len(low) != 1:
        raise ValueError(f'{f}: expected one LowCut value, found {sorted(low)}')
    cutoffs = [float(low.pop())]
    if values('DSPOffset') & {'1', 'true', 'True'}:
        dsp = values('DSPCutoffFreq')
        if len(dsp) != 1:
            raise ValueError(f'{f}: DSP offset removal is on but DSPCutoffFreq is {sorted(dsp)}')
        cutoffs.append(float(dsp.pop()))
    return tuple(cutoffs)


def highpass_lead(freq, cutoffs):
    """Phase lead (radians) of first-order high-passes in series at `freq` (Hz): the sum of arctan(fc / |f|),
    pi/2 per filter at 0 Hz."""
    f = np.abs(np.asarray(freq, float))
    return sum(np.arctan2(fc, f) for fc in cutoffs)


def fade(freq, lo_hi=FADE_HZ):
    """Share of the correction applied at `freq` (Hz): 0 below lo, 1 above hi, a raised cosine between."""
    lo, hi = lo_hi
    u = np.clip((np.abs(np.asarray(freq, float)) - lo) / (hi - lo), 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * u)


def correct_phase(x, fs, cutoffs, axis=-1, pad_s=PAD_S, fade_hz=FADE_HZ):
    """`x` (any shape; time along `axis`, sampled at `fs` Hz) with the phase lead of the given first-order
    high-passes removed and the amplitude left as it is. Returns float64. The correction fades out below
    `fade_hz`, so the mean and slow drift are left alone. Each end is padded with `pad_s` s of mirrored signal
    to keep the circular FFT from wrapping."""
    from scipy import fft
    x = np.moveaxis(np.asarray(x, dtype=float), axis, -1)
    shape, n = x.shape, x.shape[-1]
    rows = x.reshape(-1, n)
    pad = min(int(round(pad_s * fs)), n - 1)
    m = fft.next_fast_len(n + 2 * pad, real=True)
    f = fft.rfftfreq(m, 1 / fs)
    rot = np.exp(-1j * highpass_lead(f, cutoffs) * fade(f, fade_hz))
    out = np.empty_like(rows)
    for i, r in enumerate(rows):  # one row at a time: a session's 16 channels at 1 kHz would need ~700 MB at once
        rp = np.concatenate([r[pad:0:-1], r, r[-2:-pad - 2:-1]]) if pad > 0 else r
        out[i] = fft.irfft(fft.rfft(rp, m) * rot, m)[pad:pad + n]
    return np.moveaxis(out.reshape(shape), -1, axis)


def corrected(sess, x, fs=LFP_FS, axis=-1):
    """A session's LFP `x` (e.g. <region>_lfp.npy, in any units) with its headstage phase lead removed, using
    the session's own cutoffs from settings.xml."""
    return correct_phase(x, fs, headstage_cutoffs(sess), axis=axis)
