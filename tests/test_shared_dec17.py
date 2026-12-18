"""The port centers and approach, and the sniff signal, which projects kept as copies until Dec 17, 2026."""
import numpy as np
import pytest

from cbmcore import arena, paths, sniff_signal


def test_port_centers_hold_the_ports():
    c = arena.port_centers()
    xe, ye = arena.bin_edges()
    centers = arena.bin_index(*(np.array(v, float) for v in zip(*c.values())), xe, ye)
    assert set(centers) == set(arena.port_bins(xe, ye))          # PORTS_PX lies in the bins these are the centers of
    assert c['left'][0] < c['right'][0] and c['left'][1] == c['right'][1]


def test_port_approach():
    (lx, ly), (rx, _) = arena.port_centers().values()
    x, y = np.array([lx + 100.0, lx]), np.array([ly, ly])
    a = arena.port_approach(x, y, vx=np.array([-1.0, -1.0]), vy=np.zeros(2))
    d, v = a['left']
    assert np.isclose(d[0], 100 / arena.PX_PER_CM) and v[0] > 0      # moving left, toward the left port
    assert np.isnan(v[1])                                             # on the center: no direction
    assert a['right'][1][0] < 0                                       # and away from the right one


def test_candidates_find_a_clean_rhythm():
    t = np.arange(60_000)
    x = np.sin(2 * np.pi * 5 * t / sniff_signal.FS)                 # 5 sniffs/sec for 60 s
    pk, prom = sniff_signal.candidates(x)
    kept = pk[prom >= sniff_signal.PROM]
    assert abs(len(kept) - 300) <= 2
    assert np.allclose(np.diff(kept)[5:-5], 200, atol=2)


SESSION = paths.Session('cbm-odor', '9000', 'x1')


@pytest.mark.skipif(not (SESSION.preprocessed_dir / 'sniff.npy').exists(), reason='needs E:/cbm-odor')
def test_sniff_table():
    sniffs, cand, per_ms = sniff_signal.sniff_table(SESSION)
    assert len(sniffs) > 1000 and sniffs['plausible'].mean() > 0.5
    assert (cand['prominence'] >= sniff_signal.PROM_MIN).all()
