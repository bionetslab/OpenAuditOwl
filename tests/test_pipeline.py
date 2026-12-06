import json
import logging

import pytest

from openauditowl.config import ModelSettings, ReviewConfig
from openauditowl.inputs import fingerprint, prepare_inputs
from openauditowl.pipeline import run_review

SUBMIT = "openauditowl submit"
CHECK_SCRIPT = '''"""Check the README evidence for missing-evaluation."""
from pathlib import Path
text = (Path(__file__).parent.parent / 'code/repo/README.md').read_text()
assert text == 'Training only\\n'
output = Path(__file__).parent / 'out'
output.mkdir(exist_ok=True)
(output / 'readme.txt').write_text(text)
print(text)
'''
RERUN_CHECK = (
    "mkdir -p _verifier_code && cp _audit_code/check_readme.py _verifier_code/ && python _verifier_code/check_readme.py"
)


def replay(*commands):
    return ModelSettings(
        model_name="fixture",
        model_class="tests.support.ReplayModel",
        model_kwargs={"commands": list(commands)},
    )


def write_file(name, contents):
    return f"python - <<'PY'\nfrom pathlib import Path\nPath({name!r}).write_text({contents!r})\nPY"


VERDICT_COMMAND = """python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path('findings.json').read_text())
for row in data['findings']:
    row.update(verdict='keep', reason='Evidence checked', changed='nothing')
    if row['id_local'] == 'missing-baseline':
        row.update(verdict='lowered', severity='low', reason='Limited impact', changed='severity high to low')
Path('findings_verified.json').write_text(json.dumps(data))
PY"""
RESTORE_COMMAND = """python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path('findings.json').read_text())
assert len(data['findings']) == 1
assert data['findings'][0]['severity'] == 'high'
assert not Path('audit.md').exists()
for row in data['findings']:
    row.update(verdict='keep', reason='Headline conclusion affected', changed='nothing')
Path('findings_verified.json').write_text(json.dumps(data))
PY"""


def test_full_pipeline_and_resume(paper, audit_text, tmp_path):
    config = ReviewConfig(
        audit_model=replay(
            write_file("audit.md", audit_text),
            "mkdir -p _audit_code && " + write_file("_audit_code/check_readme.py", CHECK_SCRIPT),
            "python _audit_code/check_readme.py",
            SUBMIT,
        ),
        verifier_model=replay(RERUN_CHECK, VERDICT_COMMAND, SUBMIT),
        escalation_model=replay(RERUN_CHECK, RESTORE_COMMAND, SUBMIT),
    )
    before = fingerprint(paper)
    output = tmp_path / "run"
    result = run_review(paper, output, config)
    assert result["tally"] == {"total": 2, "keep": 2, "lowered": 0, "reject": 0, "cannot_verify": 0}
    assert fingerprint(paper) == before
    assert json.loads((output / "verify/work/findings_verified.json").read_text())["findings"][1]["severity"] == "low"
    assert json.loads((output / "findings_verified.json").read_text())["findings"][1]["severity"] == "high"
    for phase in ("audit", "verify", "escalate"):
        log = json.loads((output / phase / "trajectory.json").read_text())
        assert log["info"]["exit_status"] == "Submitted"
        assert log["messages"][0]["role"] == "system"
        checks = "_audit_code" if phase == "audit" else "_verifier_code"
        assert (output / phase / "work" / checks / "out/readme.txt").read_text() == "Training only\n"
    assert run_review(paper, output, config, resume=True)["tally"] == result["tally"]
    assert not (output / "attempts").exists()
    evidence = output / "audit/work/_audit_code/out/readme.txt"
    evidence.write_text("corrupted evidence")
    with pytest.raises(ValueError, match="artifact changed"):
        run_review(paper, output, config, resume=True)
    evidence.write_text("Training only\n")
    (output / "audit/work/audit.md").write_text("corrupted")
    with pytest.raises(ValueError, match="artifact changed"):
        run_review(paper, output, config, resume=True)


SCRATCH_SYMLINKS = (
    "mkdir -p _audit_code && printf hi > _audit_code/real.txt "
    "&& ln -s real.txt _audit_code/rel_link && ln -s /nonexistent _audit_code/dangling"
)


def test_scratch_symlinks_are_recorded_and_resumable(paper, audit_text, tmp_path):
    # The agent may symlink data into its scratch dir; that must not fail artifact
    # collection, and resume must re-hash the links without dereferencing them.
    config = ReviewConfig(audit_model=replay(SCRATCH_SYMLINKS, write_file("audit.md", audit_text), SUBMIT))
    output = tmp_path / "run"
    result = run_review(paper, output, config, audit_only=True)
    assert result["status"] == "completed"
    artifacts = json.loads((output / "run.json").read_text())["phases"]["audit"]["artifacts"]
    for name in ("_audit_code/real.txt", "_audit_code/rel_link", "_audit_code/dangling"):
        assert name in artifacts
    assert run_review(paper, output, config, resume=True, audit_only=True)["status"] == "completed"
    link = output / "audit/work/_audit_code/rel_link"
    link.unlink()
    link.symlink_to("changed.txt")
    with pytest.raises(ValueError, match="artifact changed"):
        run_review(paper, output, config, resume=True, audit_only=True)


def test_submit_without_artifact_is_blocked_then_recovers(paper, audit_text, tmp_path):
    # The first submit attempt happens before audit.md exists: it must be refused
    # (the agent is told what is missing) and only accepted after the file is written.
    config = ReviewConfig(audit_model=replay(SUBMIT, write_file("audit.md", audit_text), SUBMIT))
    output = tmp_path / "run"
    run_review(paper, output, config, audit_only=True)
    messages = json.loads((output / "audit/trajectory.json").read_text())["messages"]
    assert any("Submission blocked" in str(message.get("content", "")) for message in messages)
    assert (output / "audit.md").exists()


def test_submit_appended_to_a_check_command_is_accepted(paper, audit_text, tmp_path):
    config = ReviewConfig(audit_model=replay(write_file("audit.md", audit_text), "echo checked && " + SUBMIT))
    output = tmp_path / "run"
    result = run_review(paper, output, config, audit_only=True)
    assert result["status"] == "completed"
    trajectory = json.loads((output / "audit/trajectory.json").read_text())
    assert trajectory["info"]["exit_status"] == "Submitted"


def test_repeated_format_error_with_a_valid_artifact_is_accepted(paper, audit_text, tmp_path, caplog):
    # Mirrors 543: the artifact is complete and valid, but the model never emits
    # the marker and exhausts its format-error budget. Validation must decide.
    config = ReviewConfig(
        audit_model=ModelSettings(
            model_name="fixture",
            model_class="tests.support.ExhaustedFormatErrorModel",
            model_kwargs={"commands": [write_file("audit.md", audit_text)]},
        )
    )
    output = tmp_path / "run"
    with caplog.at_level(logging.WARNING, logger="openauditowl.pipeline"):
        result = run_review(paper, output, config, audit_only=True)
    assert result["status"] == "completed"
    phase = json.loads((output / "run.json").read_text())["phases"]["audit"]
    assert phase["status"] == "completed"
    assert phase["recovered_from"] == "RepeatedFormatError"
    assert json.loads((output / "findings.json").read_text())["findings"]
    trajectory = json.loads((output / "audit/trajectory.json").read_text())
    assert trajectory["info"]["exit_status"] == "RepeatedFormatError"
    assert any(
        "phase_recovered" in record.getMessage() and "RepeatedFormatError" in record.getMessage()
        for record in caplog.records
    )


def test_repeated_format_error_with_an_invalid_artifact_still_fails(paper, tmp_path):
    config = ReviewConfig(
        audit_model=ModelSettings(
            model_name="fixture",
            model_class="tests.support.ExhaustedFormatErrorModel",
            model_kwargs={"commands": [write_file("audit.md", "not a report")]},
        )
    )
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="Missing report heading"):
        run_review(paper, output, config, audit_only=True)
    assert json.loads((output / "run.json").read_text())["phases"]["audit"]["status"] == "failed"


def test_verify_recovers_from_format_errors_after_a_valid_sidecar(paper, audit_text, tmp_path):
    config = ReviewConfig(
        audit_model=replay(write_file("audit.md", audit_text), SUBMIT),
        verifier_model=ModelSettings(
            model_name="fixture",
            model_class="tests.support.ExhaustedFormatErrorModel",
            model_kwargs={"commands": [VERDICT_COMMAND]},
        ),
    )
    output = tmp_path / "run"
    result = run_review(paper, output, config)
    assert result["tally"]["total"] == 2
    verify = json.loads((output / "run.json").read_text())["phases"]["verify"]
    assert verify["status"] == "completed"
    assert verify["recovered_from"] == "RepeatedFormatError"
    assert (output / "findings_verified.json").exists()


def test_phase_without_required_artifact_fails(paper, tmp_path):
    # Never writing audit.md and never getting a passing submit is a failed phase.
    config = ReviewConfig(audit_model=replay(SUBMIT), limits={"step_limit": 1})
    output = tmp_path / "failed-run"
    with pytest.raises(RuntimeError, match="LimitsExceeded"):
        run_review(paper, output, config, audit_only=True)
    assert json.loads((output / "run.json").read_text())["phases"]["audit"]["status"] == "failed"
    assert not (output / "findings.json").exists()


def test_budgets_stop_without_marking_complete(paper, tmp_path):
    config = ReviewConfig(audit_model=replay("echo step", SUBMIT), limits={"step_limit": 1})
    output = tmp_path / "limited-run"
    with pytest.raises(RuntimeError, match="LimitsExceeded"):
        run_review(paper, output, config, audit_only=True)
    log = json.loads((output / "audit/trajectory.json").read_text())
    assert log["info"]["exit_status"] == "LimitsExceeded"
    assert json.loads((output / "run.json").read_text())["status"] == "failed"


def test_input_drift_and_nested_outputs_fail(paper, audit_text, tmp_path):
    config = ReviewConfig(audit_model=replay(write_file("audit.md", audit_text), SUBMIT))
    output = tmp_path / "run"
    run_review(paper, output, config, audit_only=True)
    (paper / "code/repo/README.md").write_text("Changed input\n")
    with pytest.raises(ValueError, match="Cannot resume"):
        run_review(paper, output, config, resume=True, audit_only=True)
    with pytest.raises(ValueError, match="non-nested"):
        run_review(paper, paper / "run", config, audit_only=True)


def test_empty_audit_needs_no_verifier_calls(paper, audit_text, tmp_path):
    from openauditowl.findings import FENCE

    config = ReviewConfig(
        audit_model=replay(write_file("audit.md", FENCE.sub("", audit_text) + "No findings identified\n"), SUBMIT),
        verifier_model=replay(),
    )
    result = run_review(paper, tmp_path / "run", config)
    assert result["tally"]["total"] == 0
    assert result["phases"]["verify"]["status"] == "skipped"


def test_pdf_page_image_reaches_the_model(paper, audit_text, tmp_path):
    from openauditowl.runtime import TOOLS

    config = ReviewConfig(
        audit_model=replay(
            f"python {TOOLS}/pdf_tools.py image paper.pdf 1",
            write_file("audit.md", audit_text),
            SUBMIT,
        ),
    )
    output = tmp_path / "run"
    run_review(paper, output, config, audit_only=True)
    trajectory = json.loads((output / "audit/trajectory.json").read_text())
    images = [
        block
        for msg in trajectory["messages"]
        if isinstance(msg.get("content"), list)
        for block in msg["content"]
        if block.get("type") == "image_url"
    ]
    assert len(images) == 1
    assert images[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_preparation_rejects_existing_destination_and_escaping_symlinks(paper, tmp_path):
    with pytest.raises(ValueError, match="already exists"):
        prepare_inputs(paper / "paper.pdf", paper, [], [])
    (paper / "code/repo/escape").symlink_to(tmp_path / "source.pdf")
    with pytest.raises(ValueError, match="symlink escapes"):
        fingerprint(paper)


def test_audit_writes_scaffold_catalog_and_uses_its_workspace(paper, audit_text, tmp_path):
    config = ReviewConfig(audit_model=replay(write_file("audit.md", audit_text), SUBMIT))
    output = tmp_path / "run"
    run_review(paper, output, config, audit_only=True)

    template = output / "audit/work/audit_template.md"
    assert template.exists()
    for heading in ("## missing", "## bug", "## difference", "## methodology"):
        assert heading in template.read_text()

    catalog = output / "evidence_catalog.md"
    assert catalog.exists() and "README.md" in catalog.read_text()
    assert (output / "audit/work/evidence_catalog.md").exists()

    system = json.loads((output / "audit/trajectory.json").read_text())["messages"][0]["content"]
    text = system if isinstance(system, str) else "".join(part.get("text", "") for part in system)
    assert "/outputs/audit/work" not in text
    assert str(output / "audit/work") in text


def test_a_new_run_refuses_a_non_empty_output(paper, tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    (output / "stale.txt").write_text("old")
    with pytest.raises(ValueError, match="empty"):
        run_review(paper, output, ReviewConfig(audit_model=replay()), audit_only=True)
    assert not (output / "run.json").exists()
    assert not (output / "audit.md").exists()


def test_a_full_review_requires_a_verifier(paper, tmp_path):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="verifier_model"):
        run_review(paper, output, ReviewConfig(audit_model=replay()))
    assert not output.exists()


def test_audit_only_skips_a_configured_verifier(paper, audit_text, tmp_path):
    # An empty verifier would fail on its first call, so a skipped phase proves none ran.
    config = ReviewConfig(
        audit_model=replay(write_file("audit.md", audit_text), SUBMIT),
        verifier_model=replay(),
    )
    result = run_review(paper, tmp_path / "run", config, audit_only=True)
    assert result["phases"]["verify"]["status"] == "skipped"


def test_resume_rejects_a_deleted_completed_artifact(paper, audit_text, tmp_path):
    config = ReviewConfig(audit_model=replay(write_file("audit.md", audit_text), SUBMIT))
    output = tmp_path / "run"
    run_review(paper, output, config, audit_only=True)
    (output / "audit/work/audit.md").unlink()
    with pytest.raises(ValueError, match="artifact changed"):
        run_review(paper, output, config, resume=True, audit_only=True)
