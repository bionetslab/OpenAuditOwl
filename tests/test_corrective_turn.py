import json
import os

import pytest

from openauditowl.config import ReviewConfig
from openauditowl.findings import validate_report
from openauditowl.pipeline import run_review

from .conftest import finding_row
from .scenarios import (
    EVAL_REPORT,
    VERIFY_FOLD,
    VERIFY_KEEP_ALL,
    arm_reports,
    fixed_report,
    merged_report,
    queued_verifier,
)
from .support import SUBMIT, queue_commands, replay


def attacked_rejected_report(paper, output, attack: str):
    queue_commands(VERIFY_KEEP_ALL, "echo 'not a report' > audit.md", SUBMIT, attack, SUBMIT)
    config = ReviewConfig(
        audit_arms=2,
        audit_model=replay(arm_reports({"audit": EVAL_REPORT, "audit2": EVAL_REPORT}), SUBMIT),
        verifier_model=queued_verifier(),
    )
    return run_review(paper, output, config)


@pytest.mark.parametrize("attack", ["rewrite", "redirect"])
def test_a_corrective_turn_cannot_rewrite_or_redirect_the_rejected_report(paper, tmp_path, attack):
    # The fresh agent has write access to the workspace, but the rejected report is
    # the host's evidence of what was wrong and must survive the turn unchanged.
    target = tmp_path / "forged-target.md"
    command = {
        "rewrite": "echo forged > report.rejected.md",
        "redirect": f"rm -f report.rejected.md && ln -s {str(target)!r} report.rejected.md",
    }[attack]
    output = tmp_path / attack
    result = attacked_rejected_report(paper, output, command)

    assert result["status"] == "completed"
    report = result["phases"]["verify"]["report"]
    assert report["source"] == "repaired"
    assert report["by"] == "host"
    assert "invalid_report" in report["reason"]
    rejected = output / "verify/work/report.rejected.md"
    assert rejected.read_text() == "not a report\n"
    assert "forged" not in rejected.read_text()
    validate_report(output / "audit.md")
    if attack == "redirect":
        # A symlink at the evidence path must not make the restore write through it.
        assert not target.exists()
        assert not rejected.is_symlink()


def test_a_hardlinked_rejected_report_cannot_corrupt_the_model_fix(paper, tmp_path):
    # The corrective turn hard-links the evidence to the report it just fixed. A
    # plain write would follow that link and overwrite the model's fix.
    report = merged_report(
        tmp_path / "merged.md",
        finding_row("missing-evaluation"),
        finding_row("missing-evaluation-a2"),
    )
    fix = fixed_report(tmp_path / "fixed.md", finding_row("missing-evaluation"))
    queue_commands(
        VERIFY_FOLD,
        report,
        SUBMIT,
        fix,
        "rm -f report.rejected.md && ln audit.md report.rejected.md",
        SUBMIT,
    )
    config = ReviewConfig(
        audit_arms=2,
        audit_model=replay(arm_reports({"audit": EVAL_REPORT, "audit2": EVAL_REPORT}), SUBMIT),
        verifier_model=queued_verifier(),
    )
    output = tmp_path / "run"
    result = run_review(paper, output, config)

    assert result["status"] == "completed"
    assert result["phases"]["verify"]["report"]["by"] == "model"
    published = (output / "audit.md").read_text()
    assert published.count("```yaml finding") == 1
    derived = json.loads((output / "findings.json").read_text())
    assert [row["id"] for row in derived["findings"]] == ["paper/missing-evaluation"]
    rejected = output / "verify/work/report.rejected.md"
    assert rejected.read_text().count("```yaml finding") == 2
    assert not os.path.samefile(rejected, output / "verify/work/audit.md")
    assert rejected.is_file() and not rejected.is_symlink()


def test_a_corrective_turn_that_deletes_the_report_is_repaired(paper, tmp_path):
    # The turn may remove the report instead of fixing it. A plain deletion cannot
    # finish the turn: the submit gate refuses to leave no `audit.md`. The turn
    # therefore deletes the file and leaves a directory at that path, which is the
    # same "the post-turn path is not a report" state. The check must not read it.
    report = merged_report(
        tmp_path / "merged.md",
        finding_row("missing-evaluation"),
        finding_row("missing-evaluation-a2"),
    )
    queue_commands(VERIFY_FOLD, report, SUBMIT, "rm -f audit.md && mkdir audit.md", SUBMIT)
    config = ReviewConfig(
        audit_arms=2,
        audit_model=replay(arm_reports({"audit": EVAL_REPORT, "audit2": EVAL_REPORT}), SUBMIT),
        verifier_model=queued_verifier(),
    )
    output = tmp_path / "run"
    result = run_review(paper, output, config)

    assert result["status"] == "completed"
    record = result["phases"]["verify"]["report"]
    assert record["source"] == "repaired"
    assert record["by"] == "host"
    published = output / "audit.md"
    assert published.is_file() and not published.is_symlink()
    validate_report(published)
    assert published.read_text().count("```yaml finding") == 1
    hidden = {"id", "id_local", "audit", "audit_md_line", "sources", "verdict", "reason", "changed"}
    published_rows = {row["id"]: row for row in json.loads((output / "findings.json").read_text())["findings"]}
    verified_rows = {row["id"]: row for row in json.loads((output / "findings_verified.json").read_text())["findings"]}
    assert published_rows.keys() == verified_rows.keys()
    for key, row in published_rows.items():
        assert {k: v for k, v in row.items() if k not in hidden} == {
            k: v for k, v in verified_rows[key].items() if k not in hidden
        }
