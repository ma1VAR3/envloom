"""Command-line interface for envloom.

Every CLI command mirrors a Python API call (see ``docs/08-api-and-integrations.md``). Commands are
added here as their phases land; this module must stay a thin layer over the library.
"""

from pathlib import Path
from typing import Annotated, NoReturn

import typer

from envloom import __version__
from envloom.config import load_config
from envloom.errors import EnvloomError
from envloom.reports import (
    Report,
    asset_pool_reports,
    estimate_cost,
    load_cost_assumptions,
    load_price_table,
    load_records,
    load_target_profile,
    onboarding_report,
    onboarding_summary,
    task_gate_report,
    workspace_summary,
    write_report_files,
)
from envloom.schemas import RepoProfile, Task, Unit, export_json_schemas
from envloom.workspace import Workspace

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


@app.command("init")
def init_cmd(
    location: Annotated[str, typer.Argument(help="Workspace directory or storage URL.")],
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="YAML config to write into the workspace.")
    ] = None,
) -> None:
    """Create a new workspace (writes envloom.yaml and migrates the catalog)."""
    try:
        with Workspace.init(location, config=config) as ws:
            typer.echo(f"initialized workspace at {ws.storage.url}")
    except EnvloomError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from None


catalog_app = typer.Typer(help="Workspace catalog (index) maintenance.")
app.add_typer(catalog_app, name="catalog")


@catalog_app.command("migrate")
def catalog_migrate(
    workspace: Annotated[
        str, typer.Option("--workspace", "-w", help="Workspace directory or storage URL.")
    ] = ".",
) -> None:
    """Upgrade the catalog schema to the current version (idempotent)."""
    try:
        with Workspace.open(workspace) as ws:  # opening runs the migrations
            typer.echo(f"catalog of {ws.storage.url} is up to date")
    except EnvloomError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from None


# --- reports (docs/11 §5) --------------------------------------------------------------------
# Inputs are JSON/JSONL files until the catalog backend lands; the library functions also accept
# a Catalog (`envloom.reports.*_from_catalog`).

report_app = typer.Typer(help="Render reports (Markdown to stdout, or JSON with --json).")
app.add_typer(report_app, name="report")

OutOpt = Annotated[
    Path | None, typer.Option("--out", help="Also write <stem>.json and <stem>.md into this dir.")
]
JsonOpt = Annotated[bool, typer.Option("--json", help="Print JSON instead of Markdown.")]


def _emit(report: Report, *, stem: str, out: Path | None, as_json: bool) -> None:
    if out is not None:
        for path in write_report_files(out, stem, report):
            typer.echo(f"wrote {path}", err=True)
    typer.echo(report.to_json() if as_json else report.to_markdown(), nl=False)


def _fail(exc: EnvloomError) -> NoReturn:
    typer.echo(f"error: {exc}", err=True)
    raise typer.Exit(2)


@report_app.command("onboarding")
def report_onboarding(
    profiles: Annotated[list[Path], typer.Argument(help="RepoProfile JSON/JSONL files.")],
    out: OutOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Onboarding report of one repo, or a multi-repo summary for several."""
    try:
        loaded = [p for path in profiles for p in load_records(path, RepoProfile)]
    except EnvloomError as exc:
        _fail(exc)
    if out is not None:
        for profile in loaded:
            write_report_files(out, f"onboarding-{profile.repo_id}", onboarding_report(profile))
    if len(loaded) == 1:
        _emit(onboarding_report(loaded[0]), stem="onboarding", out=out, as_json=as_json)
    else:
        _emit(onboarding_summary(loaded), stem="onboarding_summary", out=out, as_json=as_json)


@report_app.command("assets")
def report_assets(
    units: Annotated[list[Path], typer.Argument(help="Unit JSON/JSONL files.")],
    repo: Annotated[str | None, typer.Option(help="Only this repo ID.")] = None,
    family: Annotated[str | None, typer.Option(help="Only this family.")] = None,
    out: OutOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Asset pool report per (repo, family) found in the unit files."""
    try:
        loaded = [u for path in units for u in load_records(path, Unit)]
    except EnvloomError as exc:
        _fail(exc)
    reports = [
        r
        for r in asset_pool_reports(loaded)
        if (repo is None or r.repo_id == repo) and (family is None or r.family == family)
    ]
    if not reports:
        _fail(EnvloomError("no units match the given repo/family"))
    for r in reports:
        _emit(r, stem=f"assets-{r.repo_id}-{r.family}", out=out, as_json=as_json)


@report_app.command("workspace")
def report_workspace(
    profiles: Annotated[
        list[Path] | None, typer.Option("--profiles", help="RepoProfile JSON/JSONL files.")
    ] = None,
    units: Annotated[
        list[Path] | None, typer.Option("--units", help="Unit JSON/JSONL files.")
    ] = None,
    out: OutOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Workspace summary over repositories and unit pools."""
    try:
        repos = [p for path in profiles or [] for p in load_records(path, RepoProfile)]
        pool = [u for path in units or [] for u in load_records(path, Unit)]
    except EnvloomError as exc:
        _fail(exc)
    _emit(workspace_summary(repos, pool), stem="workspace", out=out, as_json=as_json)


@report_app.command("tasks")
def report_tasks(
    tasks: Annotated[list[Path], typer.Argument(help="Task JSON/JSONL files.")],
    label: Annotated[str, typer.Option(help="Title of the report.")] = "all tasks",
    out: OutOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Gate pass rates over materialized tasks."""
    try:
        loaded = [t for path in tasks for t in load_records(path, Task)]
    except EnvloomError as exc:
        _fail(exc)
    _emit(task_gate_report(loaded, label=label), stem="tasks", out=out, as_json=as_json)


# --- cost dry-run (docs/11 §4) ---------------------------------------------------------------

cost_app = typer.Typer(help="Cost dry-runs before spending money.")
app.add_typer(cost_app, name="cost")


@cost_app.command("estimate")
def cost_estimate(
    profile: Annotated[
        Path | None, typer.Option(help="Target profile YAML/JSON for agent rollouts.")
    ] = None,
    tasks: Annotated[int, typer.Option(min=0, help="Tasks to run.")] = 0,
    rollouts: Annotated[int, typer.Option(min=0, help="Rollouts per task.")] = 0,
    units: Annotated[int, typer.Option(min=0, help="Candidate units to build per family.")] = 0,
    family: Annotated[
        list[str] | None, typer.Option(help="Family for build-time LLM costs (repeatable).")
    ] = None,
    budget: Annotated[
        float | None, typer.Option(min=0.0, help="Total budget in USD to check against.")
    ] = None,
    config: Annotated[
        Path | None, typer.Option(help="envloom.yaml (llm.budget_usd, role toggles).")
    ] = None,
    pricing: Annotated[Path | None, typer.Option(help="Price table overriding defaults.")] = None,
    assumptions: Annotated[
        Path | None, typer.Option(help="Token assumptions overriding defaults.")
    ] = None,
    out: OutOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Estimate rollout and build-time LLM costs. Exits with 1 if over a budget."""
    try:
        estimate = estimate_cost(
            profile=load_target_profile(profile) if profile else None,
            n_tasks=tasks,
            rollouts_per_task=rollouts,
            n_units=units,
            families=family or (["bugfix"] if units else []),
            config=load_config([config]) if config else None,
            budget_usd=budget,
            prices=load_price_table(pricing),
            assumptions=load_cost_assumptions(assumptions),
        )
    except EnvloomError as exc:
        _fail(exc)
    _emit(estimate, stem="cost", out=out, as_json=as_json)
    if estimate.over_budget:
        raise typer.Exit(1)
