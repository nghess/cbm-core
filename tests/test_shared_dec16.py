"""The definitions cbm-sr, cbm-direction and cbm-ssi shared as copies until Dec 16, 2026."""
import numpy as np
import pandas as pd
import pytest

from cbmcore import arena, epochs, motion, paths, place, sniff, stats, units


def test_velocity_of_steady_motion():
    t = np.arange(300) * 33.3
    x = 100 + 10 * arena.PX_PER_CM * t / 1000             # 10 cm/s along x
    vx, vy = motion.velocity(t, x, np.full_like(t, 500.0))
    assert np.allclose(vx[20:-20], 10.0) and np.allclose(vy[20:-20], 0.0)
    assert motion.moving(t, x, np.full_like(t, 500.0))[20:-20].all()


def test_velocity_breaks_at_gaps():
    t = np.r_[np.arange(50) * 33.3, 5000 + np.arange(50) * 33.3]
    x = np.r_[np.zeros(50), np.full(50, 1000.0)]             # a jump across the gap is not movement
    assert np.allclose(motion.speed(t, x, np.zeros(100)), 0.0)


def test_active_search():
    ev = pd.DataFrame(dict(epoch=[epochs.SEARCH, epochs.SEARCH, epochs.SEARCH, epochs.RETRIEVAL],
                           target_cell=[3, np.nan, 3, 3], iti=[False, False, True, False]))
    assert epochs.active_search(ev).tolist() == [True, False, False, False]


def test_port_bins():
    x_edges, y_edges = arena.bin_edges()
    b = arena.port_bins(x_edges, y_edges)
    assert len(b) == 2 and set(arena.bin_index(*np.array(list(arena.PORTS_PX.values()), float).T, x_edges, y_edges)) == set(b)


def test_sniff_rate_per_frame():
    i_ms = np.arange(0, 10000, 125.0)                         # 8 sniffs/sec
    t = np.arange(500, 9500, 33.3)
    assert np.allclose(sniff.rate_per_frame(i_ms, np.ones(len(i_ms), bool), t), 8.0)
    n = sniff.inhalations_per_frame(i_ms, np.ones(len(i_ms), bool), t)
    assert n.sum() == np.sum((i_ms >= place.frame_edges(t)[0]) & (i_ms < place.frame_edges(t)[-1]))


SESSION = paths.Session('cbm-odor', '9005', 'x3')


@pytest.mark.skipif(not SESSION.has_units('ob'), reason='needs E:/cbm-odor')
def test_unit_scores_checks_the_sorting():
    u, _ = units.load_units(SESSION, 'ob')
    s = stats.unit_scores(SESSION, 'ob', u)
    assert list(s['cluster_id']) == list(u['cluster_id']) and {'si', 'ssi', 'stability'} <= set(s.columns)
    with pytest.raises(ValueError):
        stats.unit_scores(SESSION, 'ob', u.assign(n_spikes=u['n_spikes'] + 1))
