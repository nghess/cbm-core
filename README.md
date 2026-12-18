# cbm-core

The definitions every cbm project shares: where the data is, how to read `events.csv`, the behavioral
epochs, the arena geometry, place fields and phy units. Projects import these instead of keeping their own
copies, so a definition changes in one place.

Pure numpy / pandas / scipy, no plotting or GUI code. Python 3.10+.

## Install

Editable, into every environment that uses it:

    pip install -e d:/code/cbm-core[dev]     # [dev] adds pytest
    pytest                                   # from d:/code/cbm-core; real-data tests skip without E:/

## Modules

| Module | Contents |
|---|---|
| `cbmcore.paths` | `DATA_ROOT` (E:/, or the `CBM_DATA_ROOT` environment variable), experiments and regions; `Session(experiment, mouse, session)` with the path of every file (`stats_dir`, `is_bad`); `list_sessions(drop_bad=...)`; `BAD_SESSIONS`, `is_bad()` |
| `cbmcore.events` | `load_events()`: events.csv sorted by the ephys or Bonsai clock, bool columns cleaned; column names; `frame_durations_s()` |
| `cbmcore.epochs` | `label_epochs()`: search / retrieval / consumption (and unsplit) for every frame; `active_search()`: search with a target set and the ITI off (for flip-state comparisons) |
| `cbmcore.arena` | camera frame, the 5 x 11 target grid (`cell_bounds`, `cell_of`), long-axis zones, `PLACE_BOX`, `bin_edges`, `bin_index`; the water ports `PORTS_PX`, `port_bins` and `port_centers` (the middle row's end bins) |
| `cbmcore.motion` | the body centroid's `velocity` and `speed` (cm/s, smoothed over `SMOOTH_FRAMES` within runs without a gap over `MAX_GAP_MS`), `MIN_SPEED` (2 cm/s) and `moving` |
| `cbmcore.sniff` | cbm-sniff's inhalations on the video frames: `sniff_file`, `has_sniff`, `load_inhalations`, `rate_per_frame` (sniffs/sec), `inhalations_per_frame` |
| `cbmcore.sniff_signal` | the raw thermistor signal at 1 kHz (`load_signal`, `behavior_span`) and its per-sniff quality (`candidates`, `sniff_table`: amplitude, noise, snr, shape, plausible), from cbm-qc |
| `cbmcore.place` | `PlaceMaps`: occupancy, rate maps, Skaggs SI and circular-shuffle nulls on fixed bins; `ssi_stats`; `nearest_frame`, `frame_edges`; `upsample_rate_map` for display |
| `cbmcore.units` | `load_units()`: good/mua units of one region with spike times in ms, less the units flagged as a common signal; `dropped_units()` (one session) and `dropped_all()` (every session) for filtering tables written without it |
| `cbmcore.stats` | the per-unit tables in `<experiment>/<region>-stats/<mouse>/<session>/<name>.csv` (`ssi`, `ssi_retrieval`, `common_signal`, `sniff_locking`): `read(sess, region, name)`, `load_all(experiment, name)`, `path()`; `unit_scores(sess, region, units, ports=False)`: a load_units table with its SI, SSI and stability from `ssi.csv`, checked against the sorting (unit selection) |
| `cbmcore.outputs` | `output_dir(experiment, name, about=...)`: makes `<experiment>/output/<name>/` and writes its `_about.txt` (script or notebook, project and git commit, date, command, description, run list); `read_note()`, `save_note()`, `output_root()`. `Session.output_dir(name)` (and its older name `out_dir`) gives the per-session folder under it |
| `cbmcore.lfp` | the headstage's high-pass cutoffs from each session's Open Ephys `settings.xml` (`headstage_cutoffs`), and `correct_phase` / `corrected`, which remove their phase lead from the LFP on load (phase only) |
| `docs/events_csv.md` | what every column of events.csv means |

## Example

```python
from cbmcore import Session, load_events, label_epochs, load_units, PlaceMaps, epochs, events

sess = Session('cbm-odor', '9005', 'x3')
ev = load_events(sess)                       # sorted by timestamp_ms (ephys clock)
ev['epoch'] = label_epochs(ev)               # label before dropping any frames
units, spike_ms = load_units(sess, 'hc')     # good + mua, spike times in ms

pm = PlaceMaps(ev['timestamp_ms'], *(ev[c] for c in events.xy('nose')))
search = (ev['epoch'] == epochs.SEARCH).to_numpy()
rate = pm.grid(pm.rate_map(spike_ms[0], search))   # (n_x, n_y) spikes/sec; .T to plot
si = pm.si(spike_ms[0], search)
```

## Definitions and why

- **Epochs** (`epochs.py`): search, retrieval, consumption. (Named appetitive, consummatory and feeding
  until Oct 2026; only the names changed.) Retrieval starts when `target_cell` goes blank, not on `reward_state`'s
  rising edge: `reward_state` stays on until the next recorded poke, so an edge-triggered machine let
  retrieval run into the next search after every unrecorded poke (7.8% of found trials). A find with no
  recorded poke before the ITI is `UNSPLIT` and belongs to no epoch. Consumption keeps only frames within
  0.5 s of a poke, so it is stricter than events.csv's own `drinking` column, which is left as it is.
  Labels use `bonsai_ts`, so they are the same with or without ephys sync.
- **Place-map box** (`arena.PLACE_BOX`): x 0-888, y 25-1933 px for the SLEAP nose. Outside it fall a median
  of 0.01% of nose frames per session (at most 1.6%). The grid and zones use the full 888 x 1968 frame.
- **Bin size**: no single global value; `arena.DEFAULT_BIN_PX` = 129 px (about 2.5 cm at 50.7 px/cm, not
  1 cm) is the default for place maps, and each analysis can pass its own.
- **Occupancy** weights each frame by the interval to the next one (`events.frame_durations_s`), not by one
  interval for the whole session.
- **Units** (`units.py`): Kilosort's label overridden by phy curation; `cluster_info.tsv` not required.
  Selects exactly the units the viewers and the `cluster_info.tsv` rule (cbm-sniff, clusterless-decoding)
  did, in all 420 session-regions checked. `best_channel` is phy's `ch` (peak-to-peak of the unwhitened
  template), not the viewers' whitened-template channel, which differed for 14% of units.
- **Outputs** (`outputs.py`, `Session.output_dir`): every analysis writes under `<experiment>/output/<name>/`, so
  the top level of an experiment folder holds only the recordings and their preprocessing, and every output folder
  has an `_about.txt` saying what made it. `Session.out_dir` gave `<experiment>/<name>/` until Nov 25, 2026, when
  the 27 folders there were moved under `output/`; it now gives the same path as `output_dir`, so older callers
  find them.
- **LFP phase** (`lfp.py`, decided Dec 7, 2026): the Intan headstage puts every amplifier channel through two
  first-order high-passes (the analog fL, 2.17-2.50 Hz in cbm-odor, and the DSP offset filter, 0.146 Hz), which
  advance the LFP by arctan(fc/f): 31-34 deg at 4 Hz, 16-18 deg at 8 Hz. Sniff (a board ADC input) and spike times
  are not filtered, so LFP phase against them was off. Readers remove the lead on load, phase only: a full inverse
  would amplify drift (x22 at 0.1 Hz). The correction fades out below 0.5 Hz. LFP-LFP relations are unchanged (every
  channel has the same filters). Files on disk stay raw. Used by cbm-info, cbm-sniff (`theta_locking.py`,
  `sniff_lfp.py`) and cbm-qc (`quality.py`, `sniff_reliability.py`). References in the module docstring and the
  wiki (dec-2026-12-07-lfp-phase-correction).
- **Bad sessions** (`paths.BAD_SESSIONS`, Dec 16, 2026): the sessions every ephys analysis leaves out (d:/code/CLAUDE.md,
  "Bad sessions": cbm-odor 9004-x3 and 9003-x12, cbm-vision 9009-v4, v5 and v9), with why. Fourteen projects kept their
  own copy of this list until then; they import it now. Behavior-only analyses keep these sessions, so `list_sessions`
  leaves them in unless `drop_bad=True`.
- **Per-unit tables** (`stats.py`, Dec 16, 2026): every project reads `<region>-stats/` through `stats.read` and
  `stats.load_all` (one reader; each project had its own until then). `load_all` adds experiment, mouse (a string),
  session and region columns and leaves out bad sessions.
- **Moving, active search, ports, sniff rate per frame, unit scores** (`motion`, `epochs.active_search`, `arena.PORTS_PX`,
  `sniff`, `stats.unit_scores`; Dec 16, 2026): cbm-sr, cbm-direction and cbm-ssi each kept copies of these (identical code);
  they import them now, and their tables did not change.
- **The rest of the copies, and the sniff signal** (Dec 17, 2026): cbm-emd and cbm-remapping take `epochs.active_search`;
  cbm-task-behavior and cbm-qc's `tracked_point.py` take `motion`, `PORTS_PX`, `port_bins` and `sniff`; the port centers
  (`arena.port_centers`) replace cbm-direction's, cbm-egocentric's and cbm-task-behavior's copies. cbm-qc's sniff-signal
  reader and per-sniff quality moved to `sniff_signal`, so cbm-sniff's sniff-LFP figure no longer imports cbm-qc. None of
  their outputs changed. Not copies, so left alone: cbm-egocentric's velocity (whole-session smoothing over interpolated
  gaps), cbm-hmm's HMM speed features and cbm-decode's Kalman state velocity.
- **Not yet checked**: `arena.PX_PER_CM` (50.7, from the clickbait rig) for the cbm rig.

## What does not belong here

Plotting, GUIs, decoders, sniff detection (`sniff_signal`'s candidates measure the signal, they are not the sniffs analyses use), MUA spike detection, and the Bonsai/ephys alignment (that stays
in cbm-preprocess). Settings particular to one analysis (bin size, minimum spikes, number of shuffles,
colormaps) stay in that project's config.
