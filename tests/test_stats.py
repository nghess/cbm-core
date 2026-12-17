"""cbmcore.stats and paths.BAD_SESSIONS on a temporary data root."""
import pandas as pd

import cbmcore as cc
from cbmcore import stats


def _write(root, region, mouse, session, rows):
    d = root / 'cbm-odor' / f'{region}-stats' / mouse / session
    d.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(d / 'ssi.csv', index=False)


def test_read_and_load_all(tmp_path):
    _write(tmp_path, 'ob', '9005', 'x3', {'unit_id': [1, 2], 'ssi': [6.0, 1.0], 'stability': [0.6, 0.1]})
    _write(tmp_path, 'hc', '9005', 'x3', {'unit_id': [7], 'ssi': [9.0], 'stability': [0.9]})
    _write(tmp_path, 'ob', '9004', 'x3', {'unit_id': [3], 'ssi': [2.0], 'stability': [0.2]})   # a bad session
    sess = cc.Session('cbm-odor', '9005', 'x3', tmp_path)
    assert stats.read(sess, 'ob', 'ssi', columns=['ssi'])['ssi'].tolist() == [6.0, 1.0]
    assert stats.read(sess, 'ob', 'missing') is None
    d = stats.load_all('cbm-odor', 'ssi', root=tmp_path)
    assert d.columns[:5].tolist() == ['experiment', 'mouse', 'session', 'region', 'unit_id']
    assert sorted(zip(d.region, d.unit_id)) == [('hc', 7), ('ob', 1), ('ob', 2)]          # 9004-x3 left out
    assert len(stats.load_all('cbm-odor', 'ssi', root=tmp_path, drop_bad=False)) == 4


def test_bad_sessions():
    assert cc.is_bad('cbm-odor', 9004, 'x3') and cc.Session('cbm-vision', '9009', 'v9').is_bad
    assert not cc.is_bad('cbm-odor', '9005', 'x3')
    assert len(cc.BAD_SESSIONS) == 5


def test_dropped_all_matches_dropped_units():
    import pytest
    if not (cc.paths.DATA_ROOT / 'cbm-odor' / 'ob-stats').exists():
        pytest.skip('needs E:/')
    d = cc.units.dropped_all('cbm-odor', regions=['ob'])
    one = d[(d.mouse == '9005') & (d.session == 'x3')]
    assert sorted(one.unit_id) == cc.units.dropped_units(cc.Session('cbm-odor', '9005', 'x3'), 'ob')
