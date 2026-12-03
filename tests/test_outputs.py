import pytest

from cbmcore import outputs
from cbmcore.paths import Session


def test_output_dir_writes_note(tmp_path):
    script = tmp_path / 'cbm-x' / 'scripts' / 'run.py'
    script.parent.mkdir(parents=True)
    script.touch()
    (tmp_path / 'cbm-x' / '.git').mkdir()  # a repo root (git itself will fail on it; commit is left out)

    d = outputs.output_dir('cbm-odor', 'sr_search', about='SR maps, search only', made_by=script, root=tmp_path)
    assert d == tmp_path / 'cbm-odor' / 'output' / 'sr_search'
    note = outputs.read_note(d)
    assert note['Made by'] == 'cbm-x/scripts/run.py'
    assert note['Project'].startswith('cbm-x')
    assert note['About'] == 'SR maps, search only'
    assert len(note['runs']) == 1

    # A second run the same day by the same script keeps the description and is logged once.
    outputs.output_dir('cbm-odor', 'sr_search', made_by=script, root=tmp_path)
    note = outputs.read_note(d)
    assert note['About'] == 'SR maps, search only'
    assert len(note['runs']) == 1

    # Another script adds a run.
    other = tmp_path / 'cbm-x' / 'nb.ipynb'
    other.touch()
    outputs.output_dir('cbm-odor', 'sr_search', about='new', made_by=other, root=tmp_path)
    note = outputs.read_note(d)
    assert note['About'] == 'new' and note['Command'] == '(notebook)'
    assert note['Made by'] == 'cbm-x/scripts/run.py; cbm-x/nb.ipynb'
    assert [r.split()[2] for r in note['runs']] == ['cbm-x/scripts/run.py', 'cbm-x/nb.ipynb']


def test_extra_fields_are_kept(tmp_path):
    outputs.save_note(tmp_path, {'Made by': 'cbm-x/a.py', 'About': 'moved', 'Moved from': 'E:/cbm-odor/a/'})
    outputs.write_note(tmp_path, made_by=tmp_path / 'b.py')
    note = outputs.read_note(tmp_path)
    assert note['Moved from'] == 'E:/cbm-odor/a/' and note['About'] == 'moved'
    assert note['Made by'].startswith('cbm-x/a.py; ')


def test_output_dir_rejects_paths(tmp_path):
    for bad in ['', '../events', str(tmp_path)]:
        with pytest.raises(ValueError):
            outputs.output_dir('cbm-odor', bad, made_by='x.py', root=tmp_path)


def test_session_output_dir(tmp_path):
    s = Session('cbm-odor', '9005', 'x3', root=tmp_path)
    assert s.output_dir('sr_search') == tmp_path / 'cbm-odor' / 'output' / 'sr_search' / '9005' / 'x3'
    assert s.out_dir('sr') == s.output_dir('sr')  # the old name, kept for older callers
    assert outputs.read_note(tmp_path) == {}
