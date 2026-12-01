"""Command-line interface for envloom.

Every CLI command mirrors a Python API call (see ``docs/08-api-and-integrations.md``). Commands are
added here as their phases land; this module must stay a thin layer over the library.
"""

from pathlib import Path
from typing import Annotated

import typer

from envloom import __version__
from envloom.schemas import export_json_schemas

app = typer.Typer(
    name="envloom",
    help="Create and select RL environments for software-engineering agents on demand.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"envloom {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show the version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """Run the envloom command-line interface."""


@app.command("version")
def version_cmd() -> None:
    """Print the installed envloom version."""
    typer.echo(f"envloom {__version__}")


DEFAULT_SCHEMA_DIR = Path("schemas")

schemas_app = typer.Typer(help="JSON Schemas of envloom's persisted data models.")
app.add_typer(schemas_app, name="schemas")


@schemas_app.command("export")
def schemas_export(
    out_dir: Annotated[Path, typer.Argument(help="Directory to write *.schema.json into.")] = (
        DEFAULT_SCHEMA_DIR
    ),
) -> None:
    """Write the JSON Schema of every persisted model."""
    for path in export_json_schemas(out_dir):
        typer.echo(str(path))
