import typer

from . import __version__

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
