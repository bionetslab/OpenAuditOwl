import os

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import pymupdf
import pytest
import yaml

from openauditowl.inputs import prepare_inputs


@pytest.fixture(autouse=True)
def _isolated_agent_root(tmp_path, monkeypatch):
    monkeypatch.setenv("REVIEW_AGENT_ROOT", str(tmp_path / "agents"))


@pytest.fixture
def paper(tmp_path):
    pdf = tmp_path / "source.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        for i in range(35):
            page.insert_text((30, 30 + i * 20), f"Table {i}: reported accuracy 0.85; evaluation seed {i}.")
        document.save(pdf)
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "README.md").write_text("Training only\n")
    inputs = tmp_path / "paper"
    prepare_inputs(pdf, inputs, [repository], [])
    return inputs


def finding_row(name, **overrides):
    row = {
        "id": name,
        "category": "missing",
        "topic": "result traceability",
        "title": "No evaluation entrypoint",
        "severity": "high",
        "confidence": "high",
        "status": "finding",
        "file": "README.md",
        "line_start": 1,
        "line_end": 1,
        "quote": "Training only",
        "claim": "No evaluation entrypoint exists",
        "concern": "Cannot recompute accuracy",
        "resolution": "Release evaluation code",
        "cross_refs": [],
        "validator_pass": {"quote_match": True, "control_flow": True, "condition_satisfiable": True},
    }
    return row | overrides


def audit_report(*rows):
    """A valid audit.md with one fence per row (a name becomes a default row)."""
    entries = [finding_row(row) if isinstance(row, str) else row for row in rows]
    return (
        "# Audit\nSummary\n## Traceability\n| Paper artefact | Repo location | Status |\n"
        "|---|---|---|\n|Table 1|none|MISSING|\n## missing\n"
        + "".join(f"```yaml finding\n{yaml.safe_dump(entry)}```\n" for entry in entries)
        + "## bug\nNone\n## difference\nNone\n## methodology\nNone\n"
        "## Scoreboard\nMissing findings\n## Top take-aways\nMissing evaluation\n"
        "## Items that genuinely look fine\nTraining is documented\n"
        "## Open questions for the authors\nWhere is evaluation?\n"
    )


@pytest.fixture
def audit_text():
    return audit_report("missing-evaluation", "missing-baseline")
