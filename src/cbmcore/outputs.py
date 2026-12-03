"""Where analysis outputs go, and the note that says what made them.

Every output a cbm script or notebook writes under the data root goes in

    <data root>/<experiment>/output/<name>/            pooled tables, figures
    <data root>/<experiment>/output/<name>/<mouse>/<session>/   per-session results (Session.output_dir)

and each <name>/ folder holds a plain-text NOTE_FILE (`_about.txt`): which scripts or notebooks write it, the
project and git commit of the last run, when, the command, a one-line description, and a list of runs.
`output_dir()` makes the folder and writes the note; call it once per run, before writing.

    from cbmcore import outputs
    out = outputs.output_dir('cbm-odor', 'sr_search', about='SR direction maps, search epoch only')
    table.to_csv(out / 'sr_dirmap_units.csv', index=False)

The script is found by itself (`python script.py`, or a notebook run in VS Code or Jupyter); pass
`made_by=` where it can't be (an imported function called from elsewhere). The folders that sat at
<experiment>/<name>/ before Nov 25, 2026 were moved here that day; their notes say so ('Moved from').
"""
import datetime as _dt
import os
import socket
import subprocess
import sys
import warnings
from pathlib import Path

from . import paths

OUTPUT = paths.OUTPUT
NOTE_FILE = '_about.txt'
RUNS_HEADER = 'Runs (newest last):'
FIELDS = ('Made by', 'Project', 'About', 'Written', 'Command', 'Machine', 'cbmcore')  # in this order, then any others
_SEP = '; '


def output_root(experiment, root=None):
    """<data root>/<experiment>/output/ (not created)."""
    return Path(root if root is not None else paths.DATA_ROOT) / experiment / OUTPUT


def output_dir(experiment, name, about=None, made_by=None, root=None):
    """<data root>/<experiment>/output/<name>/, created, with its _about.txt written or updated.

    about: one line on what the folder holds; kept from the previous note when not given.
    made_by: the script or notebook writing the outputs, when it can't be found by itself.
    """
    if not name or Path(name).is_absolute() or '..' in Path(name).parts:
        raise ValueError(f'name must be a folder name under output/: {name!r}')
    d = output_root(experiment, root) / name
    d.mkdir(parents=True, exist_ok=True)
    write_note(d, about=about, made_by=made_by)
    return d


def write_note(folder, about=None, made_by=None):
    """Write or update `folder/_about.txt` for this run. 'Made by' collects every script that has written here;
    the description, other fields ('Moved from', ...) and earlier runs are kept. Never raises on a file error,
    so a batch job isn't stopped by another job writing the note at the same moment."""
    folder = Path(folder)
    try:
        old = read_note(folder)
    except OSError:
        old = {}
    src = Path(made_by) if made_by is not None else caller_file()
    if src is None:
        warnings.warn('cbmcore.outputs: could not tell which script is running; pass made_by=', stacklevel=3)
    repo = _git_root(src) if src is not None else None
    label = _label(src, repo)
    project = repo.name if repo is not None else (src.parent.name if src is not None else 'unknown')
    commit = _git_commit(repo)
    now = _dt.datetime.now().strftime('%Y-%m-%d %H:%M')
    makers = [m for m in old.get('Made by', '').split(_SEP) if m and m != label] + [label]
    fields = {k: v for k, v in old.items() if k != 'runs'}
    fields.update({
        'Made by': _SEP.join(makers),
        'Project': f'{project} ({commit})' if commit else project,
        'About': about if about is not None else old.get('About', ''),
        'Written': now,
        'Command': ' '.join([Path(sys.argv[0]).name] + sys.argv[1:]) if _is_script(src) else '(notebook)',
        'Machine': socket.gethostname(),
        'cbmcore': _cbmcore_version(),
    })
    run = f'{now}  {label}' + (f'  {commit}' if commit else '')
    runs = [r for r in old.get('runs', []) if not _same_run(r, run)] + [run]
    try:
        save_note(folder, fields, runs)
    except OSError as e:
        warnings.warn(f'cbmcore.outputs: could not write {folder / NOTE_FILE}: {e}', stacklevel=3)


def save_note(folder, fields, runs=()):
    """Write `folder/_about.txt` from a dict of fields (FIELDS first, then the rest in order) and run lines."""
    keys = [k for k in FIELDS if k in fields] + [k for k in fields if k not in FIELDS and k != 'runs']
    width = max(len(k) for k in keys) + 2
    text = '\n'.join(f'{k + ":":<{width}}{fields[k]}' for k in keys)
    text += f'\n\n{RUNS_HEADER}\n' + '\n'.join(runs) + ('\n' if runs else '')
    (Path(folder) / NOTE_FILE).write_text(text, encoding='utf-8')


def read_note(folder):
    """The fields of `folder/_about.txt` as a dict (plus 'runs', a list of lines); {} if there is none."""
    f = Path(folder) / NOTE_FILE
    if not f.exists():
        return {}
    out, runs, in_runs = {}, [], False
    for line in f.read_text(encoding='utf-8').splitlines():
        if line.strip() == RUNS_HEADER:
            in_runs = True
        elif in_runs:
            if line.strip():
                runs.append(line.strip())
        elif ':' in line:
            k, v = line.split(':', 1)
            out[k.strip()] = v.strip()
    out['runs'] = runs
    return out


def caller_file():
    """The running script, or the notebook when run in VS Code or Jupyter; None if neither can be found."""
    main = sys.modules.get('__main__')
    ns = getattr(main, '__dict__', {})
    nb = ns.get('__vsc_ipynb_file__') or _jupyter_notebook()
    if nb:
        return Path(nb).resolve()
    f = ns.get('__file__')
    if f and 'ipykernel' not in str(f) and Path(f).suffix == '.py':
        return Path(f).resolve()
    return None


def _jupyter_notebook():
    name = os.environ.get('JPY_SESSION_NAME')  # set by Jupyter Server 2+ for the kernel's notebook
    return name if name and name.endswith('.ipynb') else None


def _is_script(src):
    return src is not None and src.suffix == '.py'


def _same_run(old, new):
    """Same day, script and commit: a batch of per-session jobs is logged as one run."""
    return old[:10] == new[:10] and old[16:] == new[16:]


def _label(src, repo):
    if src is None:
        return 'unknown'
    if repo is not None:
        return f'{repo.name}/{src.relative_to(repo).as_posix()}'
    return src.as_posix()


def _git_root(src):
    for d in [src.parent, *src.parents]:
        if (d / '.git').exists():
            return d
    return None


def _git_commit(repo):
    if repo is None:
        return ''
    try:
        run = lambda *a: subprocess.run(['git', '-C', str(repo), *a], capture_output=True, text=True,
                                        timeout=10, check=True).stdout.strip()
        commit = run('rev-parse', '--short', 'HEAD')
        dirty = run('status', '--porcelain', '--untracked-files=no')
    except (OSError, subprocess.SubprocessError):
        return ''
    return f'git {commit}' + (', with uncommitted changes' if dirty else '')


def _cbmcore_version():
    from . import __version__
    return __version__
