import json
import logging
import os
import subprocess
from pathlib import Path

import typer
import yaml

from . import __version__
from .config import ReviewConfig
from .findings import extract_report, validate_report, write_json
from .inputs import prepare_inputs
from .logging_setup import LEVEL_ENV, configure_logging, log_context, log_path_for

logger = logging.getLogger("openauditowl.cli")

app = typer.Typer(
    no_args_is_help=True,
    invoke_without_command=True,
    help="Headless paper/code reproducibility audits.",
)


def _refuse(message: str):
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(1)


@app.callback()
def main(
    version: bool = typer.Option(False, "--version", help="Print the version and exit."),
) -> None:
    if version:
        typer.echo(__version__)
        raise typer.Exit()


@app.command()
def prepare(
    pdf: Path = typer.Option(..., exists=True, dir_okay=False),
    output: Path = typer.Option(..., help="New paper input directory"),
    repo: list[Path] = typer.Option([], exists=True, file_okay=False, help="Local repository; repeatable"),
    repo_url: list[str] = typer.Option([], help="Explicit author repository URL; repeatable"),
):
    """Copy a paper and local code, clone explicit URLs, and prepare searchable PDF text."""
    configure_logging(level=os.environ.get(LEVEL_ENV))
    with log_context(paper=output.name):
        logger.info(
            "prepare_start pdf=%s output=%s repos=%d urls=%d",
            pdf,
            output,
            len(repo),
            len(repo_url),
        )
        try:
            prepare_inputs(pdf, output, repo, repo_url)
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            logger.error("prepare_failed output=%s error=%s", output, exc)
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from None
        logger.info("prepare_complete output=%s", output)
    typer.echo(f"Prepared inputs in {output}")


@app.command()
def run(
    paper: Path = typer.Option(..., exists=True, file_okay=False),
    output: Path = typer.Option(..., help="Dedicated run output directory"),
    config: Path = typer.Option(..., exists=True, dir_okay=False),
    resume: bool = typer.Option(False, help="Reuse validated completed phases; retry failed phases"),
    audit_only: bool = typer.Option(False, help="Skip verification and escalation"),
    arms: int | None = typer.Option(None, min=1, max=8, help="Override audit_arms from the config for this run"),
    log_file: Path | None = typer.Option(
        None, help="Framework log file (default: <output>/review.log, or REVIEW_LOG_FILE)"
    ),
    log_level: str | None = typer.Option(None, help="DEBUG, INFO, ... (default: REVIEW_LOG_LEVEL, else INFO)"),
    quiet: bool = typer.Option(False, help="Write the framework log to the file only"),
):
    """Audit, adversarially verify, and optionally escalate changed verdicts."""
    from .pipeline import run_review
    from .runlog import PRE_EXISTING

    try:
        settings = ReviewConfig.load(config)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        _refuse(f"cannot load config {config}: {' '.join(str(exc).split())}")
    if arms is not None:
        settings = settings.model_copy(update={"audit_arms": arms})
    # Same refusals as run_review, before logging touches the output directory.
    resolved_paper, resolved_output = paper.resolve(strict=True), output.resolve()
    if resolved_output.is_relative_to(resolved_paper) or resolved_paper.is_relative_to(resolved_output):
        _refuse("Inputs and output must be separate, non-nested directories")
    if not audit_only and settings.verifier_model is None:
        _refuse("Full review requires verifier_model; use --audit-only for an audit")
    if not resume and output.exists():
        try:
            if any(entry.name not in PRE_EXISTING for entry in output.iterdir()):
                _refuse("New output directory must be empty")
        except OSError as exc:
            _refuse(f"cannot read output directory {output}: {' '.join(str(exc).split())}")
    try:
        path = configure_logging(log_file=log_file or log_path_for(output), level=log_level, quiet=quiet)
    except OSError as exc:
        _refuse(f"cannot write the framework log: {' '.join(str(exc).split())}")
    with log_context(paper=paper.name):
        logger.info(
            "command_start command=run paper=%s output=%s config=%s arms=%d resume=%s audit_only=%s log=%s",
            paper,
            output,
            config,
            settings.audit_arms,
            resume,
            audit_only,
            path,
        )
        try:
            status = run_review(paper, output, settings, resume=resume, audit_only=audit_only)
        except ValueError as exc:
            logger.error("command_refused command=run paper=%s reason=%s", paper.name, exc)
            _refuse(str(exc))
        except BaseException:
            logger.exception("command_failed command=run paper=%s", paper.name)
            raise
        logger.info("command_end command=run status=%s", status.get("status"))
    if result := status.get("tally"):
        typer.echo(
            f"{result['total']} findings: {result['keep']} kept, {result['lowered']} lowered, "
            f"{result['reject']} rejected (of which {result['cannot_verify']} cannot-verify)."
        )
    if path is not None:
        typer.echo(f"Framework log: {path}")
    typer.echo(f"Review completed: {output.resolve()}")


@app.command()
def extract(
    report: Path = typer.Argument(..., exists=True, dir_okay=False),
    output: Path = typer.Option(...),
    audit_name: str | None = typer.Option(None),
):
    """Strictly derive the findings json from a Markdown report."""
    configure_logging(level=os.environ.get(LEVEL_ENV))
    try:
        validate_report(report)
        payload = extract_report(report, audit_name)
        write_json(output, payload)
    except ValueError as exc:
        logger.warning("extract_invalid report=%s error=%s", report, exc)
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from None
    logger.info(
        "extract_complete report=%s output=%s findings=%d",
        report,
        output,
        len(payload["findings"]),
    )
    typer.echo(f"Wrote {len(payload['findings'])} findings to {output}")


@app.command()
def submit():
    """Signal that the current phase is finished (prints the submit marker)."""
    from .environment import SUBMIT_MARKER

    typer.echo(SUBMIT_MARKER)


@app.command("check-report")
def check_report(
    report: Path = typer.Argument(..., exists=True, dir_okay=False),
    audit_name: str | None = typer.Option(None),
    against: Path | None = typer.Option(
        None,
        exists=True,
        dir_okay=False,
        help="Compare every fence field with this findings sidecar (findings_verified.json)",
    ),
):
    """Validate audit.md and print the error."""
    configure_logging(level=os.environ.get(LEVEL_ENV))
    try:
        validate_report(report)
        payload = extract_report(report, audit_name)
    except ValueError as exc:
        logger.warning("report_invalid report=%s error=%s", report, exc)
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if against is not None:
        from .phases.union import report_field_differences, report_problem

        try:
            sidecar = json.loads(against.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            typer.echo(f"ERROR: cannot read {against}: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        if (
            not isinstance(sidecar, dict)
            or not isinstance(sidecar.get("findings"), list)
            or not all(isinstance(row, dict) for row in sidecar["findings"])
        ):
            typer.echo(f"ERROR: {against} is not a findings sidecar", err=True)
            raise typer.Exit(code=1)
        paper = audit_name or sidecar.get("audit")
        problem = report_problem(report, sidecar, paper)
        if problem is not None:
            logger.warning("report_mismatch report=%s sidecar=%s reason=%s", report, against, problem)
            typer.echo(f"ERROR: {problem}", err=True)
            for line in report_field_differences(report, sidecar, paper):
                typer.echo(f"  {line}", err=True)
            raise typer.Exit(code=1)
        logger.info("report_matches report=%s sidecar=%s", report, against)
        typer.echo(f"OK: {len(payload['findings'])} findings, matches {against.name}")
        return
    logger.info("report_valid report=%s findings=%d", report, len(payload["findings"]))
    typer.echo(f"OK: {len(payload['findings'])} findings")


if __name__ == "__main__":
    app()
