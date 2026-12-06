import logging
import os
import subprocess
from pathlib import Path

import typer

from . import __version__
from .findings import extract_report, validate_report, write_json
from .inputs import prepare_inputs
from .logging_setup import LEVEL_ENV, configure_logging, log_context

logger = logging.getLogger("openauditowl.cli")

app = typer.Typer(
    no_args_is_help=True,
    invoke_without_command=True,
    help="Headless paper/code reproducibility audits.",
)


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
def extract(
    report: Path = typer.Argument(..., exists=True, dir_okay=False),
    output: Path = typer.Option(...),
    audit_name: str | None = typer.Option(None),
):
    """Strictly derive an AuditOwl-compatible findings sidecar from a Markdown report."""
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


if __name__ == "__main__":
    app()
