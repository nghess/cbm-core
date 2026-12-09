"""load_units leaves out units flagged in <region>-stats/<mouse>/<session>/common_signal.csv (Dec 7, 2026)."""
import numpy as np
import pandas as pd
import pytest

from cbmcore.units import dropped_units, flag_file, flagged_units, load_units


def _session(tmp_path, flags=None):
    """A fake <exp>/ob-ks/9000/x1 with clusters 0 (3 spikes), 1 (2) and 2 (1), all good; flags: the table's rows."""
    ks = tmp_path / 'cbm-test' / 'ob-ks' / '9000' / 'x1'
    ks.mkdir(parents=True)
    clusters = np.array([0, 1, 0, 2, 1, 0])
    np.save(ks / 'spike_times.npy', np.arange(clusters.size, dtype=np.uint64) * 30)
    np.save(ks / 'spike_clusters.npy', clusters)
    pd.DataFrame(dict(cluster_id=[0, 1, 2], KSLabel=['good'] * 3)).to_csv(ks / 'cluster_KSLabel.tsv', sep='\t', index=False)
    if flags is not None:
        f = tmp_path / 'cbm-test' / 'ob-stats' / '9000' / 'x1' / 'common_signal.csv'
        f.parent.mkdir(parents=True)
        pd.DataFrame(flags).to_csv(f, index=False)
    return ks


def test_flag_file_path(tmp_path):
    ks = _session(tmp_path)
    assert flag_file(ks) == tmp_path / 'cbm-test' / 'ob-stats' / '9000' / 'x1' / 'common_signal.csv'
    assert flag_file(tmp_path / 'somewhere') is None


def test_no_table_or_no_flag_column_keeps_all(tmp_path):
    assert list(load_units(_session(tmp_path))[0]['cluster_id']) == [0, 1, 2]
    ks = _session(tmp_path / 'b', dict(unit_id=[0, 1, 2], n_spikes=[3, 2, 1], other_ratio=[0.05, 2.0, 0.1]))
    assert flagged_units(ks) == {}
    assert list(load_units(ks)[0]['cluster_id']) == [0, 1, 2]


def test_flagged_unit_dropped_unless_asked(tmp_path):
    ks = _session(tmp_path, dict(unit_id=[0, 1, 2], n_spikes=[3, 2, 1], flag=[False, True, False]))
    units, spike_ms = load_units(ks)
    assert list(units['cluster_id']) == [0, 2] and len(spike_ms) == 2
    assert list(load_units(ks, drop_flagged=False)[0]['cluster_id']) == [0, 1, 2]


def test_changed_cluster_warns_and_is_kept(tmp_path):
    ks = _session(tmp_path, dict(unit_id=[0, 1, 2], n_spikes=[3, 5, 1], flag=[False, True, False]))
    with pytest.warns(UserWarning, match='changed in phy'):
        units, _ = load_units(ks)
    assert list(units['cluster_id']) == [0, 1, 2]


def test_dropped_units_matches_load_units(tmp_path):
    ks = _session(tmp_path, dict(unit_id=[0, 1, 2], n_spikes=[3, 5, 1], flag=[True, True, False]))   # 1 has changed

    assert dropped_units(ks) == [0]
    kept = set(load_units(ks, drop_flagged=False)[0]['cluster_id']) - set(load_units(ks)[0]['cluster_id'])
    assert kept == {0}
    assert dropped_units(_session(tmp_path / 'b')) == []
