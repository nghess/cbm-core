"""The per-unit tables in <experiment>/<region>-stats/<mouse>/<session>/<name>.csv (decided Dec 1, 2026).

One short CSV per kind of statistic, one row per unit, keyed by `unit_id` (the Kilosort/phy cluster id):

    ssi.csv             SI, SSI and stability on the search epoch (cbm-ssi ssi.py); select units with it
    ssi_retrieval.csv   the same on the retrieval epoch, for comparing the two only (cbm-ssi ssi.py)
    common_signal.csv   units that are a signal common to the region's wires (cbm-qc qc/common_signal.py)
    sniff_locking.csv   sniff locking (cbm-sniff sniff-raster-python/sniff_locking.py --stats)

Every project reads them through `read` (one session) or `load_all` (every session), the one reader since Dec 16, 2026.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths
from .paths import REGIONS, Session


def stats_dir(sess, region):
    """<experiment>/<region>-stats/<mouse>/<session>/ of a cbmcore Session (not created)."""
    return sess.stats_dir(region)


def path(sess, region, name):
    """The file of one table: name 'ssi' or 'ssi.csv' gives <region>-stats/<mouse>/<session>/ssi.csv."""
    return sess.stats_dir(region) / (name if name.endswith('.csv') else f'{name}.csv')


def read(sess, region, name, columns=None, missing='none'):
    """One session's table, indexed by nothing (unit_id is a column). columns: keep only these (unit_id always kept).
    missing: 'none' returns None when the file is absent, 'raise' raises FileNotFoundError."""
    f = path(sess, region, name)
    if not f.exists():
        if missing == 'raise':
            raise FileNotFoundError(f)
        return None
    d = pd.read_csv(f)
    if columns is not None:
        d = d[['unit_id'] + [c for c in columns if c != 'unit_id']]
    return d


def load_all(experiment, name, regions=REGIONS, columns=None, drop_bad=True, root=None):
    """Every session's table pooled, with experiment, mouse, session and region columns first (mouse as a string).
    drop_bad: leave out cbmcore.paths.BAD_SESSIONS (tables written before a session was ruled out)."""
    base = Path(root if root is not None else paths.DATA_ROOT) / experiment
    frames = []
    for region in regions:
        fname = name if name.endswith('.csv') else f'{name}.csv'
        for f in sorted((base / f'{region}-stats').glob(f'*/*/{fname}')):
            mouse, session = f.parts[-3], f.parts[-2]
            sess = Session(experiment, mouse, session, root)
            if drop_bad and sess.is_bad:
                continue
            d = read(sess, region, name, columns)
            if len(d):
                frames.append(d.assign(experiment=experiment, mouse=mouse, session=session,
                                       region=region))
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    first = ['experiment', 'mouse', 'session', 'region']
    return d[first + [c for c in d.columns if c not in first]]


SSI_SCORES = {'n_spikes_map': 'n_used', 'rate': 'rate_hz', 'si': 'si', 'stability': 'stability', 'ssi': 'ssi'}


def unit_scores(sess, region, units, ports=False, name='ssi.csv', columns=SSI_SCORES):
    """units (load_units's table) with their scores from cbm-ssi's <region>-stats/.../ssi.csv: n_used, rate_hz, si,
    stability and ssi on the map frames without the water ports (the _noports columns), or with them (ports=True). The
    table must be there and from this spike sorting (the same unit ids and spike counts), else this raises: rerun
    cbm-ssi's ssi.py --overwrite. One reader for unit selection since Dec 16, 2026 (cbm-direction's data.unit_stats)."""
    f = path(sess, region, name)
    t = read(sess, region, name)
    if t is None:
        raise FileNotFoundError(f'{f}: run d:/code/cbm-ssi/ssi.py --experiment {sess.experiment}')
    t = t.set_index('unit_id')
    ids = units['cluster_id'].to_numpy()
    if not np.isin(ids, t.index).all() or (t.loc[ids, 'n_spikes'].to_numpy() != units['n_spikes'].to_numpy()).any():
        raise ValueError(f'{f} is not from this spike sorting: rerun d:/code/cbm-ssi/ssi.py with --overwrite')
    suffix = '' if ports else '_noports'
    t = t.loc[ids, [c + suffix for c in columns]].set_axis(list(columns.values()), axis=1)
    return pd.concat([units.reset_index(drop=True), t.reset_index(drop=True)], axis=1)
