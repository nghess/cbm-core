"""Kilosort/phy units of one session and brain region.

Labels: cluster_KSLabel.tsv (Kilosort's automatic good/mua; always there) overridden cluster by cluster
by cluster_group.tsv when that file is headed 'group', i.e. once someone has curated in phy. So every
cluster is labelled good, mua or noise without needing cluster_info.tsv, which phy only writes when a
session is opened in it (three cbm-odor hc sessions never were). This is the cluster viewers' rule.

Flagged units (decided Dec 7, 2026): load_units leaves out units flagged as not cells in
<experiment>/<region>-stats/<mouse>/<session>/common_signal.csv (cbm-qc `qc/common_signal.py`: spikes that are a
signal common to the region's wires, not a cell on one tetrode), unless drop_flagged=False. The table's `flag` column
marks them; without the file or the column nothing is left out. A flag counts only while the cluster's spike count
still matches the table's, since phy curation can change a cluster after it was flagged; a mismatch warns and keeps
the unit. cbm-qc's 9_common_signal.ipynb is the report of who is flagged and why. The rule that sets the flag
(decided Dec 8, 2026): the same waveform at a similar size on most of the region's wires, wire_r >= 0.95 and
all_evenness >= 0.6 (cbm-qc `qc/common_signal.py` RULE). dropped_units gives the ids load_units leaves out, for
tables made before the flags (filter them by these ids).
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

FS_HZ = 30000.0  # Kilosort sample rate of spike_times.npy
INCLUDE_LABELS = ('good', 'mua')
FLAG_FILE = 'common_signal.csv'  # in <experiment>/<region>-stats/<mouse>/<session>/


def _labels(path):
    """{cluster_id: label} of a phy cluster_*.tsv, and whether it is headed 'group' (curated)."""
    df = pd.read_csv(path, sep='\t')
    col = 'group' if 'group' in df.columns else 'KSLabel'
    return dict(zip(df['cluster_id'].astype(int), df[col].fillna('').astype(str))), col == 'group'


def cluster_labels(ks_dir):
    """{cluster_id: label} and the set of ids whose label comes from phy curation."""
    ks_dir = Path(ks_dir)
    labels, _ = _labels(ks_dir / 'cluster_KSLabel.tsv')
    curated = set()
    group_file = ks_dir / 'cluster_group.tsv'
    if group_file.exists():
        group, is_group = _labels(group_file)
        if is_group:
            labels.update(group)
            curated = set(group)
    return labels, curated


def _best_channels(ks_dir, ids):
    """phy's best channel ('ch' in cluster_info.tsv) of each cluster: the channel with the largest
    peak-to-peak amplitude of its unwhitened template (templates.npy @ whitening_mat_inv.npy). Computed
    from the templates, so it is there without cluster_info.tsv; that file's 'ch' is used for clusters
    without their own template (made by merging or splitting in phy), else -1. This rule reproduces phy's
    'ch' for all 12,077 units checked (Oct 2026); the viewers' largest absolute value of the whitened
    template disagreed for 14% of them."""
    ks_dir = Path(ks_dir)
    templates = np.load(ks_dir / 'templates.npy', mmap_mode='r') if (ks_dir / 'templates.npy').exists() else None
    unwhiten = np.load(ks_dir / 'whitening_mat_inv.npy') if (ks_dir / 'whitening_mat_inv.npy').exists() else None
    info_ch = {}
    if (ks_dir / 'cluster_info.tsv').exists():
        info = pd.read_csv(ks_dir / 'cluster_info.tsv', sep='\t')
        if 'ch' in info.columns:
            info_ch = dict(zip(info['cluster_id'].astype(int), info['ch'].astype(int)))
    out = []
    for cid in ids:
        if templates is not None and cid < len(templates):
            t = np.asarray(templates[cid], dtype=float)
            if unwhiten is not None:
                t = t @ unwhiten
            out.append(int(np.argmax(np.ptp(t, axis=0))))
        else:
            out.append(info_ch.get(cid, -1))
    return out


def flag_file(ks_dir):
    """<experiment>/<region>-stats/<mouse>/<session>/common_signal.csv for a <experiment>/<region>-ks/<mouse>/<session>
    folder, or None for a folder not laid out that way."""
    ks_dir = Path(ks_dir)
    if len(ks_dir.parts) < 4 or not ks_dir.parts[-3].endswith('-ks'):
        return None
    region = ks_dir.parts[-3].removesuffix('-ks')
    return ks_dir.parents[2] / f'{region}-stats' / ks_dir.parts[-2] / ks_dir.parts[-1] / FLAG_FILE


def flagged_units(ks_dir):
    """{cluster_id: n_spikes} of the units flagged in the session's common_signal.csv ({} without one or its flag)."""
    f = flag_file(ks_dir)
    if f is None or not f.exists():
        return {}
    t = pd.read_csv(f)
    if 'flag' not in t.columns:
        return {}
    t = t[t['flag'].fillna(False).astype(bool)]
    return dict(zip(t['unit_id'].astype(int), t['n_spikes'].astype(int)))


def dropped_units(source, region=None):
    """The cluster ids load_units leaves out as flagged (drop_flagged=True): flagged in common_signal.csv and with the
    spike count the table recorded. A sorted list; [] without a table or flags."""
    ks_dir = Path(source.ks_dir(region) if hasattr(source, 'ks_dir') else source)
    flagged = flagged_units(ks_dir)
    if not flagged:
        return []
    ids, counts = np.unique(np.load(ks_dir / 'spike_clusters.npy').ravel(), return_counts=True)
    n_now = dict(zip(ids.astype(int), counts.astype(int)))
    return sorted(c for c, n in flagged.items() if n_now.get(c) == n)


def dropped_all(experiment, regions=('hc', 'ob'), root=None):
    """Every session's dropped units (dropped_units) as one table: experiment, mouse, session, region, unit_id. For
    filtering pooled tables written without load_units (Dec 16, 2026); reads spike_clusters.npy only for sessions with
    a flag."""
    from . import paths, stats
    t = stats.load_all(experiment, FLAG_FILE, regions=regions, columns=['flag'], drop_bad=False, root=root)
    if t.empty or 'flag' not in t.columns:
        return pd.DataFrame(columns=['experiment', 'mouse', 'session', 'region', 'unit_id'])
    t = t[t['flag'].fillna(False).astype(bool)]
    rows = []
    for (mouse, session, region), _ in t.groupby(['mouse', 'session', 'region']):
        for c in dropped_units(paths.Session(experiment, mouse, session, root), region):
            rows.append((experiment, mouse, session, region, c))
    return pd.DataFrame(rows, columns=['experiment', 'mouse', 'session', 'region', 'unit_id'])


def load_units(source, region=None, include=INCLUDE_LABELS, min_spikes=0, drop_flagged=True):
    """(units, spike_ms) of one region: a DataFrame with a row per unit (cluster_id, region, label,
    curated, best_channel, n_spikes) and a list of each unit's spike times (ms, ephys clock), in the same
    order.

    source: a paths.Session (with `region`) or a Kilosort/phy folder. Units are the clusters with spikes
    whose label is in `include` (clusters missing from both label files have label '' and are left out
    unless '' is included) and with at least min_spikes spikes over the whole session. drop_flagged: leave out
    the units flagged in common_signal.csv (module docstring).
    """
    ks_dir = Path(source.ks_dir(region) if hasattr(source, 'ks_dir') else source)
    spike_times = np.load(ks_dir / 'spike_times.npy').ravel()
    spike_clusters = np.load(ks_dir / 'spike_clusters.npy').ravel()
    labels, curated = cluster_labels(ks_dir)

    order = np.argsort(spike_clusters, kind='stable')  # spike times stay sorted within a cluster
    ids, starts, counts = np.unique(spike_clusters[order], return_index=True, return_counts=True)
    units = pd.DataFrame(dict(cluster_id=ids.astype(int), start=starts, n_spikes=counts))
    units['label'] = [labels.get(int(c), '') for c in units['cluster_id']]
    keep = units['label'].isin(include) & (units['n_spikes'] >= min_spikes)
    if drop_flagged:
        flagged = flagged_units(ks_dir)
        n_now = dict(zip(units['cluster_id'], units['n_spikes']))
        stale = [c for c, n in flagged.items() if c in n_now and n_now[c] != n]
        if stale:
            warnings.warn(f'{ks_dir}: flagged clusters {stale} have changed in phy since {FLAG_FILE} was written, so '
                          f'they are kept; rerun cbm-qc qc/common_signal.py --overwrite for this session', stacklevel=2)
        keep &= ~units['cluster_id'].isin([c for c, n in flagged.items() if n_now.get(c) == n])
    units = units[keep].reset_index(drop=True)

    spike_ms = [spike_times[order[a:a + n]] * (1000.0 / FS_HZ) for a, n in zip(units['start'], units['n_spikes'])]
    units['region'] = region if region is not None else ks_dir.parts[-3].removesuffix('-ks')
    units['curated'] = units['cluster_id'].isin(curated)
    units['best_channel'] = _best_channels(ks_dir, units['cluster_id'])
    units = units[['cluster_id', 'region', 'label', 'curated', 'best_channel', 'n_spikes']]
    return units, spike_ms
