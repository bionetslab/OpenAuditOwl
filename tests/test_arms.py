import json
import os
import stat
from functools import partial
from pathlib import Path

import pytest

from openauditowl.config import Limits, ModelSettings, ReviewConfig
from openauditowl.environment import paper_links
from openauditowl.findings import report_scaffold, validate_report
from openauditowl.phases.audit import validate_audit
from openauditowl.phases.runner import DeadlineExceeded, PhaseRunner
from openauditowl.phases.union import render_report
from openauditowl.phases.verification import _replace_with_bytes, ensure_report, write_audit_outputs
from openauditowl.pipeline import run_review
from openauditowl.runlog import RunLog, identity_for
from openauditowl.runtime import task_prompt
from openauditowl.slots import AgentSlots

from .conftest import audit_report, finding_row
from .support import queue_commands
from .test_pipeline import SUBMIT, replay, write_file

SEED_ROW = finding_row(
    "no-seed",
    category="methodology",
    title="No seed",
    claim="Training uses no seed",
    file="code/repo/train.py",
    line_start=1,
    line_end=2,
)
SEED_REPORT = audit_report(SEED_ROW)
EVAL_REPORT = audit_report("missing-evaluation")

VERIFY_KEEP_ALL = """python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path('findings.json').read_text())
for row in data['findings']:
    row.update(verdict='keep', reason='Evidence checked', changed='nothing')
Path('findings_verified.json').write_text(json.dumps(data))
PY"""

VERIFY_FOLD = """python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path('findings.json').read_text())
rows = {row['id']: dict(row) for row in data['findings']}
keep, duplicate = sorted(rows)
rows[keep].update(verdict='keep', reason='Evidence checked', changed='nothing')
rows[duplicate].update(
    verdict='reject',
    reason=f'duplicate of {keep}: same missing entrypoint',
    changed='duplicate',
    duplicate_of=keep,
)
Path('findings_verified.json').write_text(json.dumps({'findings': list(rows.values())}))
PY"""


def merged_report(path: Path, *rows) -> str:
    """A merged report to hand the verifier, rendered by the host's own renderer."""
    path.write_text(render_report({"audit": "paper", "findings": list(rows)}), encoding="utf-8")
    return f"cp {path} audit.md"


def arm_reports(reports: dict[str, str]) -> str:
    """One replayed command that writes a different report per arm.

    Both arms replay the same command, which is the point: they get the same
    prompt and the same model. They differ only by their private sandbox, so the
    fixture branches on ``$HOME`` exactly like a real arm would differ only by what
    it happened to find.
    """
    return f"""python - <<'PY'
import os
from pathlib import Path
reports = {reports!r}
Path("audit.md").write_text(reports[Path(os.environ["HOME"]).parent.name])
PY"""


@pytest.fixture(autouse=True)
def _reset_replay_queue():
    queue_commands()
    yield
    queue_commands()


def build_config(arm_command: str, verdicts: str, *, report: str | None = None) -> ReviewConfig:
    commands = [verdicts] + ([report] if report else []) + [SUBMIT]
    return ReviewConfig(
        audit_arms=2,
        audit_model=replay(arm_command, SUBMIT),
        verifier_model=replay(*commands),
    )


def test_two_arms_union_into_one_verified_review(paper, tmp_path):
    report = merged_report(tmp_path / "merged.md", finding_row("missing-evaluation"), SEED_ROW)
    config = build_config(arm_reports({"audit": EVAL_REPORT, "audit2": SEED_REPORT}), VERIFY_KEEP_ALL, report=report)
    output = tmp_path / "run"
    result = run_review(paper, output, config)

    assert result["tally"] == {
        "total": 2,
        "keep": 2,
        "lowered": 0,
        "reject": 0,
        "cannot_verify": 0,
        "raw_total": 2,
        "duplicate": 0,
    }
    verified = json.loads((output / "findings_verified.json").read_text())
    assert {row["id"] for row in verified["findings"]} == {
        "paper/missing-evaluation",
        "paper/no-seed",
    }
    audited = json.loads((output / "findings.json").read_text())
    assert [row["sources"] for row in audited["findings"]] == [["audit"], ["audit2"]]
    assert "verdict" not in audited["findings"][0]
    union = json.loads((output / "union.json").read_text())
    assert union["counts"]["raw"] == 2
    for name in ("audit-1.md", "audit-2.md", "audit.md"):
        assert (output / name).exists()
    assert json.loads((output / "run.json").read_text())["phases"]["audit2"]["status"] == "completed"
    assert result["phases"]["verify"]["report"] == {"source": "accepted"}


def test_duplicate_rows_are_folded_and_counted_apart(paper, tmp_path):
    report = merged_report(tmp_path / "merged.md", finding_row("missing-evaluation"))
    config = build_config(arm_reports({"audit": EVAL_REPORT, "audit2": EVAL_REPORT}), VERIFY_FOLD, report=report)
    output = tmp_path / "run"
    result = run_review(paper, output, config)

    # The slug collided, so the second row was disambiguated instead of lost.
    judged = json.loads((output / "verify/work/findings_judged.json").read_text())
    assert {row["id"] for row in judged["findings"]} == {
        "paper/missing-evaluation",
        "paper/missing-evaluation-a2",
    }
    verified = json.loads((output / "findings_verified.json").read_text())
    assert len(verified["findings"]) == 1
    assert verified["findings"][0]["sources"] == ["audit", "audit2"]
    assert result["tally"] == {
        "total": 1,
        "keep": 1,
        "lowered": 0,
        "reject": 0,
        "cannot_verify": 0,
        "raw_total": 2,
        "duplicate": 1,
    }
    union = json.loads((output / "union.json").read_text())
    assert union["slug_collisions"] == ["missing-evaluation"]
    assert list(union["folds"].values()) == ["paper/missing-evaluation"]
    audited = json.loads((output / "findings.json").read_text())
    assert [row["id"] for row in audited["findings"]] == ["paper/missing-evaluation"]


def test_a_failed_arm_does_not_lose_the_review(paper, tmp_path):
    config = build_config(
        arm_reports({"audit": EVAL_REPORT, "audit2": "not a report"}),
        """python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path('findings.json').read_text())
for row in data['findings']:
    row.update(verdict='keep', reason='ok', changed='nothing')
Path('findings_verified.json').write_text(json.dumps(data))
PY""",
    )
    output = tmp_path / "run"
    result = run_review(paper, output, config)

    assert result["status"] == "completed"
    assert result["phases"]["audit2"]["status"] == "failed"
    assert result["tally"]["total"] == 1
    # With one surviving arm the run is a plain single-arm review: no union.
    assert not (output / "union.json").exists()
    assert not (output / "audit-2.md").exists()
    assert (output / "findings_verified.json").exists()


def test_resume_reuses_arms_and_verification(paper, tmp_path):
    report = merged_report(tmp_path / "merged.md", finding_row("missing-evaluation"), SEED_ROW)
    config = build_config(arm_reports({"audit": EVAL_REPORT, "audit2": SEED_REPORT}), VERIFY_KEEP_ALL, report=report)
    output = tmp_path / "run"
    first = run_review(paper, output, config)
    # Replaying the same config must not call any model twice.
    again = run_review(paper, output, config, resume=True)
    assert again["tally"] == first["tally"]
    assert not (output / "attempts").exists()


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


def test_an_empty_audit_may_declare_itself_in_the_scoreboard(tmp_path):
    # The scaffold has no finding fences and an all-zero scoreboard; it used to
    # fail on the wording check alone.
    (tmp_path / "audit.md").write_text(report_scaffold(), encoding="utf-8")
    assert validate_audit(tmp_path, paper_name="paper") == ["audit.md", "findings.json"]


def test_an_empty_audit_still_has_to_say_so(tmp_path):
    text = report_scaffold().replace("| missing | 0 |", "| missing | 1 |")
    (tmp_path / "audit.md").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="all-zero scoreboard"):
        validate_audit(tmp_path, paper_name="paper")


def test_an_empty_audit_accepts_the_phrase_alone(tmp_path):
    text = report_scaffold().replace("| missing | 0 |", "| missing | 1 |")
    (tmp_path / "audit.md").write_text(text + "\nNo findings identified.\n", encoding="utf-8")
    assert validate_audit(tmp_path, paper_name="paper") == ["audit.md", "findings.json"]


def test_ensure_report_records_a_missing_report(tmp_path):
    payload = {"audit": "paper", "findings": [finding_row("missing-evaluation")]}
    assert ensure_report(tmp_path, payload, "paper") == {"source": "missing"}
    assert (tmp_path / "audit.md").exists()


# ------------------------------------------------------------------- runner


def test_a_phase_that_runs_out_of_steps_keeps_a_valid_artifact(paper, tmp_path):
    # LimitsExceeded used to discard a complete report; the validator decides now.
    config = ReviewConfig(
        audit_model=replay(write_file("audit.md", EVAL_REPORT)),
        limits=Limits(step_limit=1),
    )
    identity = identity_for(paper, config)
    output = tmp_path / "run"
    with RunLog.open(output, identity, resume=False) as log:
        runner = PhaseRunner(
            output=output,
            paper=paper,
            snapshot=identity["input_snapshot"],
            config=config,
            log=log,
            slots=AgentSlots(None),
        )
        result = runner.run(
            "audit",
            kind="audit",
            model=config.audit_model,
            prompt=task_prompt("audit", "paper", vision=False),
            links=paper_links(paper),
            validator=partial(validate_audit, paper_name="paper"),
            arms=1,
        )
    assert not result.reused
    assert result.stats["recovered_from"] == "LimitsExceeded"
    record = json.loads((output / "run.json").read_text())["phases"]["audit"]
    assert record["status"] == "completed"
    assert record["recovered_from"] == "LimitsExceeded"


def test_changed_inputs_invalidate_a_completed_phase(paper, tmp_path):
    config = ReviewConfig(audit_model=replay(write_file("audit.md", EVAL_REPORT), SUBMIT))
    identity = identity_for(paper, config)
    output = tmp_path / "run"
    kwargs = {
        "kind": "audit",
        "model": config.audit_model,
        "prompt": task_prompt("audit", "paper", vision=False),
        "links": paper_links(paper),
        "validator": partial(validate_audit, paper_name="paper"),
        "arms": 1,
    }
    with RunLog.open(output, identity, resume=False) as log:
        runner = PhaseRunner(
            output=output,
            paper=paper,
            snapshot=identity["input_snapshot"],
            config=config,
            log=log,
            slots=AgentSlots(None),
        )
        assert not runner.run("audit", inputs={"upstream": "one"}, **kwargs).reused
        assert runner.run("audit", inputs={"upstream": "one"}, **kwargs).reused
        assert not (output / "attempts").exists()
        assert not runner.run("audit", inputs={"upstream": "two"}, **kwargs).reused
        assert (output / "attempts").exists()


def test_deadline_blocks_a_phase_before_it_starts(paper, tmp_path):
    config = ReviewConfig(audit_model=replay(SUBMIT))
    identity = identity_for(paper, config)
    output = tmp_path / "run"
    with RunLog.open(output, identity, resume=False) as log:
        runner = PhaseRunner(
            output=output,
            paper=paper,
            snapshot=identity["input_snapshot"],
            config=config,
            log=log,
            slots=AgentSlots(None),
            deadline=0.0,
        )
        with pytest.raises(DeadlineExceeded):
            runner.run(
                "audit",
                kind="audit",
                model=config.audit_model,
                prompt="task",
                links=paper_links(paper),
                validator=partial(validate_audit, paper_name="paper"),
                arms=1,
            )
    assert Path(output / "run.json").exists()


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


VERIFY_LOWER = """python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path('findings.json').read_text())
for row in data['findings']:
    row.update(verdict='keep', reason='Evidence checked', changed='nothing')
    if row['id'].endswith('missing-evaluation'):
        row.update(verdict='lowered', severity='low', changed='severity high to low')
Path('findings_verified.json').write_text(json.dumps(data))
PY"""

RESTORE_SEVERITY = """python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path('findings.json').read_text())
for row in data['findings']:
    row.update(verdict='keep', reason='Headline conclusion affected', changed='nothing')
Path('findings_verified.json').write_text(json.dumps(data))
PY"""


def fixed_report(path: Path, *rows) -> str:
    """A correct report to hand the verifier in the corrective turn."""
    return merged_report(path, *rows)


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


MALFORMED_YAML_REPORT = """# Audit — paper

## Traceability
| Paper artefact | Repo location | Status |
|---|---|---|
| Table 1 | none | MISSING |

## missing
```yaml finding
id: [unclosed
category: missing
```

## bug
None

## difference
None

## methodology
None

## Scoreboard
| Category | # findings | Max severity | Note |
|---|---|---|---|
| missing | 1 | high | |

## Top take-aways
- Missing evaluation

## Items that genuinely look fine
- Training is documented

## Open questions for the authors
- Where is evaluation?
"""


def queued_verifier() -> ModelSettings:
    return ModelSettings(
        model_name="fixture",
        model_class="tests.support.QueuedReplayModel",
        model_kwargs={},
    )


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


VERIFY_REJECT = """python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path('findings.json').read_text())
for row in data['findings']:
    row.update(verdict='reject', reason='Not reproducible: no evaluation entrypoint', changed='nothing')
Path('findings_verified.json').write_text(json.dumps(data))
PY"""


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


def test_write_audit_outputs_refuses_a_symlinked_report(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    target = tmp_path / "elsewhere.md"
    (output / "audit.md").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        write_audit_outputs(output, {"audit": "paper", "findings": []}, arms=[])
    assert not target.exists()


def test_a_corrective_turn_cannot_rewrite_the_rejected_report(paper, tmp_path):
    # The fresh agent has write access to the workspace, but the rejected report is
    # the host's evidence of what was wrong and must survive the turn unchanged.
    queue_commands(
        VERIFY_KEEP_ALL,
        "echo 'not a report' > audit.md",
        SUBMIT,
        "echo forged > report.rejected.md",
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
    report = result["phases"]["verify"]["report"]
    assert report["source"] == "repaired"
    assert report["by"] == "host"
    assert "invalid_report" in report["reason"]
    rejected = (output / "verify/work/report.rejected.md").read_text()
    assert rejected == "not a report\n"
    assert "forged" not in rejected
    validate_report(output / "audit.md")


def test_a_corrective_turn_cannot_redirect_the_rejected_report(paper, tmp_path):
    # A symlink at the evidence path must not make the restore write through it.
    target = tmp_path / "forged-target.md"
    queue_commands(
        VERIFY_KEEP_ALL,
        "echo 'not a report' > audit.md",
        SUBMIT,
        f"rm -f report.rejected.md && ln -s {str(target)!r} report.rejected.md",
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
    rejected = output / "verify/work/report.rejected.md"
    assert not target.exists()
    assert not rejected.is_symlink()
    assert rejected.read_text() == "not a report\n"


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


def test_republishing_refuses_a_symlinked_arm_report(paper, tmp_path):
    config = ReviewConfig(
        audit_arms=2,
        audit_model=replay(arm_reports({"audit": EVAL_REPORT, "audit2": EVAL_REPORT}), SUBMIT),
    )
    output = tmp_path / "run"
    run_review(paper, output, config, audit_only=True)
    target = tmp_path / "elsewhere.md"
    (output / "audit-2.md").unlink()
    (output / "audit-2.md").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        run_review(paper, output, config, resume=True, audit_only=True)
    assert not target.exists()


def test_replace_with_bytes_preserves_the_existing_mode(tmp_path):
    path = tmp_path / "audit.md"
    path.write_text("old")
    path.chmod(0o640)
    _replace_with_bytes(path, b"new")
    assert path.read_text() == "new"
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert not list(tmp_path.glob(".audit.md.*"))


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
