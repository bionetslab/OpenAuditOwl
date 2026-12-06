from typer.testing import CliRunner

from openauditowl import __version__
from openauditowl.cli import app


def test_version_flag():
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_command_surface():
    names = {command.name or command.callback.__name__ for command in app.registered_commands}
    assert names == {"prepare", "extract", "submit", "run", "check-report"}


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


def test_run_refuses_a_full_review_without_a_verifier(paper, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("audit_model:\n  model_name: fixture\n  model_class: tests.support.ReplayModel\n")
    output = tmp_path / "out"
    result = CliRunner().invoke(app, ["run", "--paper", str(paper), "--output", str(output), "--config", str(config)])
    assert result.exit_code == 1
    assert "Error: Full review requires verifier_model" in result.output
    assert "Traceback" not in result.output
    assert not output.exists()


def test_run_reports_an_invalid_config_as_one_error(paper, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("audit_model: []\n")
    output = tmp_path / "out"
    result = CliRunner().invoke(app, ["run", "--paper", str(paper), "--output", str(output), "--config", str(config)])
    assert result.exit_code == 1
    assert result.output.count("Error:") == 1
    assert "Traceback" not in result.output


def test_run_refuses_a_non_empty_output_before_logging(paper, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        "audit_model:\n  model_name: fixture\n  model_class: tests.support.ReplayModel\n"
        "verifier_model:\n  model_name: fixture\n  model_class: tests.support.ReplayModel\n"
    )
    output = tmp_path / "out"
    output.mkdir()
    (output / "stale.txt").write_text("keep\n")
    result = CliRunner().invoke(app, ["run", "--paper", str(paper), "--output", str(output), "--config", str(config)])
    assert result.exit_code == 1
    assert "New output directory must be empty" in result.output
    assert "Traceback" not in result.output
    assert [entry.name for entry in output.iterdir()] == ["stale.txt"]
