from typer.testing import CliRunner

from openauditowl.cli import app
from openauditowl.findings import report_scaffold
from openauditowl.runtime import task_prompt


def test_scaffold_has_every_required_section():
    text = report_scaffold()
    for heading in ("## missing", "## bug", "## difference", "## methodology"):
        assert heading in text
    for label in (
        "traceability",
        "scoreboard",
        "top take-aways",
        "items that genuinely look fine",
        "open questions for the authors",
    ):
        assert label in text.lower()


def test_check_report_accepts_scaffold(tmp_path):
    report = tmp_path / "audit.md"
    report.write_text(report_scaffold())
    result = CliRunner().invoke(app, ["check-report", str(report)])
    assert result.exit_code == 0, result.output
    assert "OK: 0 findings" in result.output


def test_check_report_prints_missing_heading(tmp_path):
    report = tmp_path / "audit.md"
    report.write_text(report_scaffold().replace("## methodology", "## method"))
    result = CliRunner().invoke(app, ["check-report", str(report)])
    assert result.exit_code == 1
    assert "Missing report heading" in result.output


def test_audit_prompt_points_at_scaffold_and_validator():
    prompt = task_prompt("audit", "ns", vision=False)
    assert "audit_template.md" in prompt
    assert "openauditowl check-report" in prompt


def test_submit_command_prints_the_marker():
    result = CliRunner().invoke(app, ["submit"])
    assert result.exit_code == 0
    assert result.output.strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def test_extractor_rejects_a_report_the_host_would_reject(tmp_path):
    # 1800 submitted a report without `## missing`; its own `extract.py` check passed
    # because the extractor only parsed fences. The extractor now validates first.
    import subprocess
    import sys

    report = tmp_path / "audit.md"
    report.write_text(report_scaffold().replace("## missing", "## 3. Findings"))
    result = subprocess.run(
        [sys.executable, "-m", "openauditowl.extract", str(report), "--out", str(tmp_path / "f.json")],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Missing report heading: ## missing" in result.stderr


def test_check_report_against_names_the_differing_field(tmp_path):
    import json

    from openauditowl.phases.union import render_report

    from .conftest import finding_row

    payload = {
        "audit": "paper",
        "findings": [finding_row("no-dependency-spec") | {"id": "paper/no-dependency-spec"}],
    }
    report = tmp_path / "audit.md"
    report.write_text(render_report(payload))
    sidecar = tmp_path / "findings_verified.json"
    sidecar.write_text(json.dumps(payload))

    ok = CliRunner().invoke(app, ["check-report", str(report), "--against", str(sidecar)])
    assert ok.exit_code == 0, ok.output
    assert "matches findings_verified.json" in ok.output

    # The verifier lowered a row but left the old grade in the report.
    sidecar.write_text(json.dumps({"audit": "paper", "findings": [payload["findings"][0] | {"severity": "low"}]}))
    bad = CliRunner().invoke(app, ["check-report", str(report), "--against", str(sidecar)])
    assert bad.exit_code == 1
    assert "no-dependency-spec.severity" in bad.output


def test_check_report_rejects_a_wrong_shaped_sidecar(tmp_path):
    report = tmp_path / "audit.md"
    report.write_text(report_scaffold())
    sidecar = tmp_path / "findings_verified.json"
    for payload in ("[]", '{"audit": "paper", "findings": [1]}'):
        sidecar.write_text(payload)
        result = CliRunner().invoke(app, ["check-report", str(report), "--against", str(sidecar)])
        assert result.exit_code == 1, payload
        assert "ERROR: " in result.output, payload
        assert "is not a findings sidecar" in result.output, payload
        assert "Traceback" not in result.output, payload


def test_verifier_prompt_asks_for_the_sidecar_check():
    prompt = task_prompt("verify", "paper", vision=False, arms=2)
    assert "--against findings_verified.json" in prompt
    assert "byte for byte" in prompt
