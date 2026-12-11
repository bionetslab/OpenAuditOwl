import json
import stat

import pytest

from openauditowl.config import ModelSettings, ReviewConfig
from openauditowl.findings import validate_report
from openauditowl.phases.verification import _replace_with_bytes, ensure_report, write_audit_outputs
from openauditowl.pipeline import run_review

from .conftest import finding_row
from .scenarios import (
    EVAL_REPORT,
    MALFORMED_YAML_REPORT,
    SEED_REPORT,
    VERIFY_FOLD,
    VERIFY_KEEP_ALL,
    arm_reports,
    build_config,
    fixed_report,
    merged_report,
    queued_verifier,
)
from .support import SUBMIT, queue_commands, replay, write_file


def test_a_malformed_merged_report_is_repaired_not_fatal(paper, tmp_path):
    config = build_config(
        arm_reports({"audit": EVAL_REPORT, "audit2": SEED_REPORT}),
        VERIFY_KEEP_ALL,
        report="echo 'not a report' > audit.md",
    )
    output = tmp_path / "run"
    result = run_review(paper, output, config)
    assert result["status"] == "completed"
    assert "## missing" in (output / "audit.md").read_text()
    assert json.loads((output / "findings.json").read_text())["findings"]


def test_ensure_report_records_a_missing_report(tmp_path):
    payload = {"audit": "paper", "findings": [finding_row("missing-evaluation")]}
    assert ensure_report(tmp_path, payload, "paper") == {"source": "missing"}
    assert (tmp_path / "audit.md").exists()


def test_a_report_that_keeps_folded_rows_is_replaced_and_kept(paper, tmp_path, caplog):
    # The verifier folded a duplicate in its sidecar but left both rows in the
    # merged report. The host must reject the report, keep it for analysis, and
    # still publish a report that matches the surviving findings.
    import logging

    report = merged_report(
        tmp_path / "merged.md",
        finding_row("missing-evaluation"),
        finding_row("missing-evaluation-a2"),
    )
    # A shared queue keeps the corrective turn from replaying the whole phase.
    # The corrective turn rewrites the sidecar too, exactly like a live agent can.
    queue_commands(VERIFY_FOLD, report, SUBMIT, VERIFY_FOLD, SUBMIT)
    config = ReviewConfig(
        audit_arms=2,
        audit_model=replay(arm_reports({"audit": EVAL_REPORT, "audit2": EVAL_REPORT}), SUBMIT),
        verifier_model=ModelSettings(
            model_name="fixture",
            model_class="tests.support.QueuedReplayModel",
            model_kwargs={},
        ),
    )
    with caplog.at_level(logging.WARNING, logger="openauditowl.phases.verification"):
        result = run_review(paper, tmp_path / "run", config)

    assert result["status"] == "completed"
    assert result["tally"]["duplicate"] == 1
    rejected = tmp_path / "run" / "verify" / "work" / "report.rejected.md"
    assert rejected.exists() and rejected.read_text().count("```yaml finding") == 2
    published = (tmp_path / "run" / "audit.md").read_text()
    assert published.count("```yaml finding") == 1
    assert any("report_repaired reason=id_set_diff" in record.getMessage() for record in caplog.records)
    report_record = result["phases"]["verify"]["report"]
    assert report_record["source"] == "repaired"
    assert report_record["by"] == "host"
    assert "id_set_diff" in report_record["reason"]
    # The corrective turn must not overwrite the host's authoritative sidecar.
    verified = json.loads((tmp_path / "run" / "findings_verified.json").read_text())
    assert [row["id"] for row in verified["findings"]] == ["paper/missing-evaluation"]


def test_the_verifier_gets_the_exact_diff_and_fixes_its_own_report(paper, tmp_path):
    # An earlier batch hit this four times: the verifier folded
    # duplicates in its sidecar and left those rows in the report. Replacing the
    # prose is the fallback; handing back the host's exact diff is the first move.
    report = merged_report(
        tmp_path / "merged.md",
        finding_row("missing-evaluation"),
        finding_row("missing-evaluation-a2"),
    )
    fix = fixed_report(tmp_path / "fixed.md", finding_row("missing-evaluation"))
    queue_commands(VERIFY_FOLD, report, SUBMIT, fix, SUBMIT)
    config = ReviewConfig(
        audit_arms=2,
        audit_model=replay(arm_reports({"audit": EVAL_REPORT, "audit2": EVAL_REPORT}), SUBMIT),
        verifier_model=ModelSettings(
            model_name="fixture",
            model_class="tests.support.QueuedReplayModel",
            model_kwargs={},
        ),
    )
    output = tmp_path / "run"
    result = run_review(paper, output, config)

    assert result["status"] == "completed"
    record = result["phases"]["verify"]["report"]
    assert record["source"] == "repaired" and record["by"] == "model"
    assert "id_set_diff" in record["reason"]
    # The original stays for analysis; the published report is the one the model fixed.
    assert (output / "verify/work/report.rejected.md").read_text().count("```yaml finding") == 2
    assert (output / "audit.md").read_text().count("```yaml finding") == 1
    # The turn is recorded where the phase can be audited from.
    task = (output / "verify/task-feedback-1.md").read_text()
    assert "in the report but not in the sidecar" in task
    assert "check-report audit.md --against findings_verified.json" in task
    assert (output / "verify/trajectory-feedback-1.json").exists()
    # The corrective turn is charged to the phase, not silently free.
    assert result["phases"]["verify"]["followup_turns"] == 1
    assert result["phases"]["verify"]["model_calls"] == 5


def test_a_report_with_unparseable_yaml_is_repaired_by_the_host(paper, tmp_path):
    # Every required heading is present, so validate_report passes and the YAML is
    # what makes the report unusable. The host keeps it and renders a valid one.
    queue_commands(VERIFY_KEEP_ALL, write_file("audit.md", MALFORMED_YAML_REPORT), SUBMIT, "true", SUBMIT)
    config = ReviewConfig(
        audit_arms=2,
        audit_model=replay(arm_reports({"audit": EVAL_REPORT, "audit2": EVAL_REPORT}), SUBMIT),
        verifier_model=queued_verifier(),
    )
    output = tmp_path / "run"
    result = run_review(paper, output, config)

    assert result["status"] == "completed"
    assert (output / "verify/work/report.rejected.md").exists()
    validate_report(output / "audit.md")
    report = result["phases"]["verify"]["report"]
    assert report["source"] == "repaired"
    assert report["by"] == "host"
    assert "unparseable_report" in report["reason"]


def test_write_audit_outputs_refuses_a_symlinked_report(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    target = tmp_path / "elsewhere.md"
    (output / "audit.md").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        write_audit_outputs(output, {"audit": "paper", "findings": []}, arms=[])
    assert not target.exists()


def test_replace_with_bytes_preserves_the_existing_mode(tmp_path):
    path = tmp_path / "audit.md"
    path.write_text("old")
    path.chmod(0o640)
    _replace_with_bytes(path, b"new")
    assert path.read_text() == "new"
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert not list(tmp_path.glob(".audit.md.*"))
