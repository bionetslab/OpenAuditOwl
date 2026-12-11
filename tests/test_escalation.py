import json

from openauditowl.config import ReviewConfig
from openauditowl.pipeline import run_review

from .conftest import finding_row
from .scenarios import (
    EVAL_REPORT,
    RESTORE_SEVERITY,
    SEED_REPORT,
    SEED_ROW,
    VERIFY_LOWER,
    VERIFY_REJECT,
    arm_reports,
    merged_report,
)
from .support import SUBMIT, replay, write_file


def test_escalation_that_changes_a_report_field_republishes_the_report(paper, tmp_path):
    # The escalator restores a severity the verifier had lowered. The merged report
    # carries severity but not the verdict, so it has to be re-rendered from the
    # final findings; the pre-escalation report stays as evidence.
    report = merged_report(tmp_path / "merged.md", finding_row("missing-evaluation"), SEED_ROW)
    config = ReviewConfig(
        audit_arms=2,
        audit_model=replay(arm_reports({"audit": EVAL_REPORT, "audit2": SEED_REPORT}), SUBMIT),
        verifier_model=replay(VERIFY_LOWER, report, SUBMIT),
        escalation_model=replay(RESTORE_SEVERITY, SUBMIT),
    )
    output = tmp_path / "run"
    result = run_review(paper, output, config)

    assert result["status"] == "completed"
    assert set(result["phases"]) == {"audit", "audit2", "verify", "escalate"}
    verified = {row["id_local"]: row for row in json.loads((output / "findings_verified.json").read_text())["findings"]}
    assert verified["missing-evaluation"]["severity"] == "high"
    published = {row["id_local"]: row for row in json.loads((output / "findings.json").read_text())["findings"]}
    assert published["missing-evaluation"]["severity"] == "high"
    table = [
        line for line in (output / "audit.md").read_text().splitlines() if line.startswith("| missing-evaluation |")
    ]
    assert table and "| high |" in table[0]
    before = (output / "escalate" / "audit.pre-escalation.md").read_text()
    assert "| missing-evaluation | missing | low |" in before


def test_a_verdict_only_escalation_does_not_rerender_the_report(paper, tmp_path):
    # The report carries no verdict, so restoring every row to keep leaves it valid
    # and there is nothing to archive or re-render.
    config = ReviewConfig(
        audit_model=replay(write_file("audit.md", EVAL_REPORT), SUBMIT),
        verifier_model=replay(VERIFY_REJECT, SUBMIT),
        escalation_model=replay(RESTORE_SEVERITY, SUBMIT),
    )
    output = tmp_path / "run"
    result = run_review(paper, output, config)

    assert result["status"] == "completed"
    verified = json.loads((output / "findings_verified.json").read_text())
    assert [row["verdict"] for row in verified["findings"]] == ["keep"]
    assert not (output / "escalate" / "audit.pre-escalation.md").exists()
