"""cbmcore.lfp: the headstage cutoffs from settings.xml, and the phase correction on signals put through the same
first-order high-passes."""
import numpy as np
import pytest
from scipy.signal import butter, lfilter

from cbmcore import lfp, paths

FS = 1000.0
CUTOFFS = (2.17, 0.146)


def headstage(x, cutoffs=CUTOFFS, fs=FS):
    """x through first-order high-passes in series (causal, as in the hardware)."""
    for fc in cutoffs:
        b, a = butter(1, fc, 'highpass', fs=fs)
        x = lfilter(b, a, x)
    return x


def phase_at(x, f, fs=FS):
    """Phase (rad) and amplitude of the f Hz component of x (a whole number of cycles)."""
    t = np.arange(len(x)) / fs
    c = 2 * np.mean(x * np.exp(-2j * np.pi * f * t))
    return np.angle(c), np.abs(c)


def test_lead_formula():
    assert np.degrees(lfp.highpass_lead(4.0, (2.17,))) == pytest.approx(28.5, abs=0.1)
    assert lfp.highpass_lead(0.0, CUTOFFS) == pytest.approx(np.pi)


@pytest.mark.parametrize('f', [1.0, 2.0, 4.0, 8.0, 40.0])
def test_phase_restored(f):
    """A sine put through both filters leads the original by arctan(fc/f) summed; corrected, it matches the
    original's phase to < 0.5 deg, with the amplitude the filters left."""
    t = np.arange(int(120 * FS)) / FS
    x = np.sin(2 * np.pi * f * t + 0.3)
    y = headstage(x)
    mid = slice(int(30 * FS), int(90 * FS))  # past the filters' start-up
    px, ax = phase_at(x[mid], f)
    py, ay = phase_at(y[mid], f)
    lead = np.angle(np.exp(1j * (py - px)))
    assert lead == pytest.approx(lfp.highpass_lead(f, CUTOFFS), abs=np.radians(0.5))
    z = lfp.correct_phase(y, FS, CUTOFFS)
    pz, az = phase_at(z[mid], f)
    assert np.degrees(abs(np.angle(np.exp(1j * (pz - px))))) < 0.5
    assert az == pytest.approx(ay, rel=0.01)


def test_broadband_lag_removed():
    """Noise through the filters: corrected, its cross-correlation with the original peaks at lag 0 with r near 1
    in the 2-12 Hz band, where uncorrected it is lower."""
    from scipy.signal import sosfiltfilt
    rng = np.random.default_rng(0)
    x = rng.standard_normal(int(300 * FS))
    band = butter(4, (2, 12), 'bandpass', fs=FS, output='sos')
    xb = sosfiltfilt(band, x)
    y = headstage(x)
    z = lfp.correct_phase(y, FS, CUTOFFS)
    mid = slice(int(20 * FS), int(280 * FS))
    r_y = np.corrcoef(xb[mid], sosfiltfilt(band, y)[mid])[0, 1]
    r_z = np.corrcoef(xb[mid], sosfiltfilt(band, z)[mid])[0, 1]
    assert r_z > 0.99 > r_y


def test_shape_axis_dtype():
    x = np.random.default_rng(1).integers(-500, 500, (3, 4000)).astype(np.int16)
    z = lfp.correct_phase(x, FS, CUTOFFS)
    assert z.shape == x.shape and z.dtype == float
    zt = lfp.correct_phase(x.T, FS, CUTOFFS, axis=0)
    np.testing.assert_allclose(zt.T, z)


def test_slow_drift_left_alone():
    """Below the fade (0.1 Hz) nothing is rotated: a 0.03 Hz drift and the mean come back as they were."""
    t = np.arange(int(600 * FS)) / FS
    x = 50 + 20 * np.sin(2 * np.pi * 0.03 * t)
    z = lfp.correct_phase(x, FS, CUTOFFS)
    mid = slice(int(100 * FS), int(500 * FS))
    np.testing.assert_allclose(z[mid], x[mid], atol=0.05)
    assert lfp.fade(0.05) == 0 and lfp.fade(0.3) == pytest.approx(0.5) and lfp.fade(0.6) == 1


def write_settings(path, low='2.166463041453921', dsp='0.1457129257077072', on='1'):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'<SETTINGS><EDITOR><CUSTOM_PARAMETERS LowCut="{low}" HighCut="7603.7" DSPOffset="{on}" '
                    f'DSPCutoffFreq="{dsp}"/></EDITOR><FILTER low_cut="100.0" high_cut="5000.0"/></SETTINGS>')


def test_cutoffs_from_settings(tmp_path):
    sess = paths.Session('cbm-odor', '9000', 'x3', root=tmp_path)
    f = tmp_path / 'cbm-odor' / 'open-ephys' / 'cbmo_9000_2026-05-20_12-00-00_x3' / 'Record Node 101' / 'settings.xml'
    write_settings(f)
    assert lfp.settings_file(sess) == f
    assert lfp.headstage_cutoffs(sess) == pytest.approx((2.166463041453921, 0.1457129257077072))
    assert lfp.settings_file(paths.Session('cbm-odor', '9000', 'x30', root=tmp_path)) is None


def test_later_experiment_settings(tmp_path):
    """A folder whose only settings file is settings_2.xml (9005-x1), and two files that disagree."""
    sess = paths.Session('cbm-odor', '9005', 'x1', root=tmp_path)
    node = tmp_path / 'cbm-odor' / 'open-ephys' / 'cbmo_9005_2026-07-29_14-23-56_x1' / 'Record Node 101'
    write_settings(node / 'settings_2.xml')
    assert lfp.headstage_cutoffs(sess) == pytest.approx((2.166463041453921, 0.1457129257077072))
    (node / 'settings.xml').write_text('<SETTINGS><X LowCut="2.5" DSPOffset="1" DSPCutoffFreq="0.1457129257077072"/></SETTINGS>')
    with pytest.raises(ValueError):
        lfp.headstage_cutoffs(sess)


def test_cutoffs_dsp_off(tmp_path):
    f = tmp_path / 'a' / 'settings.xml'
    write_settings(f, on='0')
    assert lfp.headstage_cutoffs(settings=f) == pytest.approx((2.166463041453921,))


def test_missing_settings(tmp_path):
    with pytest.raises(FileNotFoundError):
        lfp.headstage_cutoffs(paths.Session('cbm-odor', '9000', 'x3', root=tmp_path))


@pytest.mark.skipif(not (paths.DATA_ROOT / 'cbm-odor' / 'open-ephys').exists(), reason='needs E:/')
def test_real_sessions():
    """Every cbm-odor session with ephys has fL 2.1-2.6 Hz and the DSP filter on (152 sessions, Dec 2026)."""
    n = 0
    for s in paths.list_sessions('cbm-odor', regions=('hc', 'ob')):
        if lfp.settings_file(s) is None:
            continue  # (none in cbm-odor, Dec 2026)
        c = lfp.headstage_cutoffs(s)
        assert len(c) == 2 and 2.1 < c[0] < 2.6 and c[1] == pytest.approx(0.1457, abs=1e-3)
        n += 1
    assert n > 100
