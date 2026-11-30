"""Smoke tests: the package imports, reports a version, and the CLI runs."""

from typer.testing import CliRunner

import envloom
from envloom.cli import app

runner = CliRunner()


def test_version_is_a_string() -> None:
    assert isinstance(envloom.__version__, str)
    assert envloom.__version__


def test_cli_version_flag() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.startswith("envloom ")


def test_cli_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert envloom.__version__ in result.stdout


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "envloom" in result.stdout
