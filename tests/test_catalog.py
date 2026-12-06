import json
import os

import pytest

from openauditowl.catalog import build_catalog, ensure_catalog


def _paper(tmp_path):
    code = tmp_path / "paper" / "code" / "repo"
    code.mkdir(parents=True)
    (code / "train.py").write_text(
        '"""Train."""\n\nclass Model:\n    def forward(self):\n        pass\n\ndef main():\n    pass\n'
    )
    (code / "data.csv").write_text("a,b\n1,2\n3,4\n")
    notebook = {
        "cells": [
            {"cell_type": "markdown", "source": ["# Title"]},
            {"cell_type": "code", "source": ["print(1)"]},
        ]
    }
    (code / "plots.ipynb").write_text(json.dumps(notebook))
    return tmp_path / "paper"


def test_catalog_maps_code_data_and_notebooks(tmp_path):
    text = build_catalog(_paper(tmp_path))
    assert "class Model" in text and "def forward" in text and "def main" in text
    assert "columns (2): a, b" in text
    assert "cell 0 [markdown]" in text and "cell 1 [code]" in text


def test_catalog_tolerates_missing_code(tmp_path):
    paper = tmp_path / "empty"
    paper.mkdir()
    assert "# Evidence catalog" in build_catalog(paper)


def test_ensure_catalog_is_written_once(tmp_path):
    paper = _paper(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    first = ensure_catalog(paper, run)
    assert first is not None and first.exists()
    first.write_text("cached")
    second = ensure_catalog(paper, run)
    assert second == first and second.read_text() == "cached"


def test_catalog_tolerates_a_csv_cell_above_the_default_field_limit(tmp_path):
    # A released repository ships a ~190 KB cell. csv.Error (not OSError) aborted
    # the run while the catalog was being built.
    paper = _paper(tmp_path)
    (paper / "code" / "repo" / "wide.csv").write_text("id,blob\n1," + "x" * 200_000 + "\n2,small\n")
    text = build_catalog(paper)
    assert "wide.csv" in text
    assert "unreadable" not in text.split("wide.csv", 1)[1][:400]
    assert "columns (2): id, blob" in text
    assert "x" * 200 not in text  # the cell is truncated, not echoed
    assert len(text) < 60_000


def test_catalog_tolerates_malformed_notebooks(tmp_path):
    # json.loads succeeds for all of these, so shape errors used to escape as
    # AttributeError/TypeError and abort the whole catalog build.
    paper = _paper(tmp_path)
    code = paper / "code" / "repo"
    bodies = {
        "broken.ipynb": '{"cells": [null]}',
        "null.ipynb": '{"cells": null}',
        "count.ipynb": '{"cells": 5}',
        "list.ipynb": "[]",
        "str.ipynb": '{"cells": ["x"]}',
        "source.ipynb": '{"cells": [{"source": null}, {"source": [1, 2]}]}',
    }
    for name, body in bodies.items():
        (code / name).write_text(body)
    text = build_catalog(paper)
    assert "cell 0 [markdown]" in text  # the valid notebook is still indexed
    for name in bodies:
        assert name in text


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_ensure_catalog_returns_none_when_code_is_unreadable(tmp_path):
    paper = _paper(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    code = paper / "code"
    code.chmod(0o000)
    try:
        assert ensure_catalog(paper, run) is None
    finally:
        code.chmod(0o755)
    assert not (run / "evidence_catalog.md").exists()


def test_catalog_does_not_log_the_repo_own_escape_warnings(tmp_path):
    # Repos with regexes like '\d' used to emit one SyntaxWarning per line into
    # the framework log at run start; the catalog scan silences them.
    import warnings

    paper = _paper(tmp_path)
    (paper / "code" / "repo" / "regex.py").write_text(r"PATTERN = '\d+'" + "\n")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build_catalog(paper)
    assert not [item for item in caught if item.category is SyntaxWarning]
