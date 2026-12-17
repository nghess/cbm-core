"""The per-unit tables in <experiment>/<region>-stats/<mouse>/<session>/<name>.csv (decided Dec 1, 2026).

One short CSV per kind of statistic, one row per unit, keyed by `unit_id` (the Kilosort/phy cluster id):

    ssi.csv             SI, SSI and stability on the search epoch (cbm-ssi ssi.py); select units with it
    ssi_retrieval.csv   the same on the retrieval epoch, for comparing the two only (cbm-ssi ssi.py)
    common_signal.csv   units that are a signal common to the region's wires (cbm-qc qc/common_signal.py)
    sniff_locking.csv   sniff locking (cbm-sniff sniff-raster-python/sniff_locking.py --stats)

Every project reads them through `read` (one session) or `load_all` (every session), the one reader since Dec 16, 2026.
"""
from pathlib import Path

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
