from typer.testing import CliRunner

from openauditowl import __version__
from openauditowl.cli import app


def test_version_flag():
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_command_surface():
    names = {command.name or command.callback.__name__ for command in app.registered_commands}
    assert names == {"prepare", "extract", "submit"}


def test_submit_prints_the_marker():
    result = CliRunner().invoke(app, ["submit"])
    assert result.exit_code == 0
    assert result.stdout.strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def test_extract_rejects_a_report_missing_a_heading(tmp_path, audit_text):
    report = tmp_path / "audit.md"
    report.write_text(audit_text.replace("## missing\n", ""))
    output = tmp_path / "findings.json"
    result = CliRunner().invoke(app, ["extract", str(report), "--output", str(output)])
    assert result.exit_code == 1
    assert not output.exists()
