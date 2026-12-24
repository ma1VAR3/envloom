"""Command-line interface for envloom.

Every CLI command mirrors a Python API call (see ``docs/08-api-and-integrations.md``). Commands are
added here as their phases land; this module must stay a thin layer over the library.
"""

import json
from pathlib import Path
from typing import Annotated, NoReturn, cast

import typer

from envloom import __version__
from envloom.config import load_config
from envloom.errors import EnvloomError
from envloom.families.registry import get_family, list_families
from envloom.introspect import Description, describe
from envloom.onboarding import list_curated
from envloom.reports import (
    PlanKind,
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
from envloom.runner.base import BuiltinAgent
from envloom.schemas import RepoProfile, Task, Unit, export_json_schemas
from envloom.schemas.profile import TargetProfile
from envloom.schemas.variant import VariantSpec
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


# --- workspace operations (docs/08 §2) --------------------------------------------------------

WorkspaceOpt = Annotated[
    str, typer.Option("--workspace", "-w", help="Workspace directory or storage URL.")
]


def _open(workspace: str) -> Workspace:
    try:
        return Workspace.open(workspace)
    except EnvloomError as exc:
        _fail(exc)


def _echo_json(data: object) -> None:
    typer.echo(json.dumps(data, indent=2, sort_keys=True, default=str))


@app.command("onboard")
def onboard_cmd(
    refs: Annotated[
        list[str] | None,
        typer.Argument(
            help="Repository refs: git URL[@ref], local path, pypi:<name>, curated:<name>."
        ),
    ] = None,
    file: Annotated[
        Path | None, typer.Option("--file", help="File with one ref per line ('#' comments).")
    ] = None,
    visibility: Annotated[
        str | None,
        typer.Option(help="public or private; required for git, local and archive refs."),
    ] = None,
    parallel: Annotated[int, typer.Option(min=1, help="Repositories onboarded at once.")] = 4,
    workspace: WorkspaceOpt = ".",
) -> None:
    """Onboard repositories into the workspace (docs/03). Exits 1 if any failed."""
    all_refs = list(refs or [])
    if file is not None:
        lines = file.read_text(encoding="utf-8").splitlines()
        all_refs += [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    if not all_refs:
        _fail(EnvloomError("no repository refs given"))
    if visibility not in (None, "public", "private"):
        _fail(EnvloomError("--visibility must be public or private"))
    with _open(workspace) as ws:
        try:
            result = ws.onboard(
                all_refs,
                visibility=visibility,  # type: ignore[arg-type]  # checked above
                parallel=parallel,
            ).wait()
        except EnvloomError as exc:
            _fail(exc)
        _echo_json(result)
        if isinstance(result, dict) and result.get("failed"):
            raise typer.Exit(1)


repos_app = typer.Typer(help="Onboarded repositories and accept/reject decisions.")
app.add_typer(repos_app, name="repos")


@repos_app.command("list")
def repos_list(workspace: WorkspaceOpt = ".") -> None:
    """One line per repository: ID, status, recommendation, usable tests."""
    with _open(workspace) as ws:
        for r in ws.catalog.list_repos():
            rec = r.feasibility.recommendation if r.feasibility else "-"
            hold = " holdout" if r.holdout else ""
            typer.echo(f"{r.repo_id}\t{r.status}{hold}\t{rec}\t{r.tests.total} tests\t{r.name}")


@repos_app.command("show")
def repos_show(
    repo: Annotated[str, typer.Argument(help="Repo ID.")], workspace: WorkspaceOpt = "."
) -> None:
    """The repository's profile as JSON, plus family eligibility."""
    with _open(workspace) as ws:
        try:
            profile = ws.catalog.get_repo(repo)
            eligible = ws.eligibility(repo)
        except EnvloomError as exc:
            _fail(exc)
        body = profile.model_dump(mode="json")
        body["eligible_families"] = {
            k: {"eligible": ok, "reason": why} for k, (ok, why) in eligible.items()
        }
        _echo_json(body)


def _decide(action: str, repo_ids: list[str], workspace: str) -> None:
    with _open(workspace) as ws:
        try:
            {"accept": ws.accept, "reject": ws.reject, "holdout": ws.set_holdout}[action](repo_ids)
        except EnvloomError as exc:
            _fail(exc)
    typer.echo(f"{action}: {' '.join(repo_ids)}")


@repos_app.command("accept")
def repos_accept(
    repos: Annotated[list[str], typer.Argument(help="Repo IDs.")], workspace: WorkspaceOpt = "."
) -> None:
    """Accept repositories for asset builds and task generation."""
    _decide("accept", repos, workspace)


@repos_app.command("reject")
def repos_reject(
    repos: Annotated[list[str], typer.Argument(help="Repo IDs.")], workspace: WorkspaceOpt = "."
) -> None:
    """Reject repositories."""
    _decide("reject", repos, workspace)


@repos_app.command("holdout")
def repos_holdout(
    repos: Annotated[list[str], typer.Argument(help="Repo IDs.")], workspace: WorkspaceOpt = "."
) -> None:
    """Hold repositories out for overfitting detection (D-09)."""
    _decide("holdout", repos, workspace)


@repos_app.command("curated")
def repos_curated() -> None:
    """The curated registry of pinned public repositories (onboard with curated:<name>)."""
    for entry in list_curated():
        typer.echo(f"curated:{entry.name}\t{entry.ref}\t{entry.license}\t{entry.expected}")


assets_app = typer.Typer(help="Asset pools (units) per repository and family.")
app.add_typer(assets_app, name="assets")


@assets_app.command("build")
def assets_build(
    family: Annotated[
        list[str] | None, typer.Option(help="Family to build (repeatable; default: all enabled).")
    ] = None,
    repo: Annotated[
        list[str] | None, typer.Option(help="Repo ID (repeatable; default: all accepted).")
    ] = None,
    workspace: WorkspaceOpt = ".",
) -> None:
    """Build asset pools for accepted repositories (docs/04); default: enabled, installed ones."""
    with _open(workspace) as ws:
        installed = set(list_families())
        families = family or [
            n
            for n in sorted(ws.config.families)
            if n in installed and ws.family_config(n).get("enabled", True)
        ]
        try:
            result = ws.build_assets(families, repo_ids=repo).wait()
        except EnvloomError as exc:
            _fail(exc)
        _echo_json(result)


tasks_app = typer.Typer(help="Variant specs and materialized Harbor tasks.")
app.add_typer(tasks_app, name="tasks")


@tasks_app.command("sample")
def tasks_sample(
    family: Annotated[str, typer.Option(help="Family name.")],
    repo: Annotated[str, typer.Option(help="Repo ID.")],
    n: Annotated[int, typer.Option("-n", min=1, help="Number of specs.")] = 5,
    units: Annotated[int, typer.Option(min=1, help="Units per task.")] = 1,
    seed: Annotated[int | None, typer.Option(help="Seed (default: workspace seed).")] = None,
    workspace: WorkspaceOpt = ".",
) -> None:
    """Print random valid variant specs as JSONL (for inspection; sessions use the teacher)."""
    with _open(workspace) as ws:
        try:
            specs = ws.sample_specs(family, repo, n=n, units_per_task=units, seed=seed)
        except EnvloomError as exc:
            _fail(exc)
    for spec in specs:
        typer.echo(spec.model_dump_json())


@tasks_app.command("materialize")
def tasks_materialize(
    specs: Annotated[Path, typer.Argument(help="Variant spec JSON or JSONL file.")],
    gates: Annotated[bool, typer.Option(help="Run the validation gates.")] = True,
    determinism: Annotated[bool, typer.Option(help="Also check determinism.")] = True,
    workspace: WorkspaceOpt = ".",
) -> None:
    """Materialize variant specs into tasks/<task_id>/ (docs/04 §5). Exits 1 if any is invalid."""
    try:
        loaded = load_records(specs, VariantSpec)
    except EnvloomError as exc:
        _fail(exc)
    invalid = 0
    with _open(workspace) as ws:
        for spec in loaded:
            try:
                task = ws.materialize(spec, run_gates=gates, check_determinism=determinism)
            except EnvloomError as exc:
                typer.echo(f"{spec.variant_id}\terror\t{exc}", err=True)
                invalid += 1
                continue
            failed = [g.name for g in task.gates if not g.passed]
            invalid += task.status != "valid"
            typer.echo(f"{task.task_id}\t{task.status}\t{task.path}\t{','.join(failed)}")
    if invalid:
        raise typer.Exit(1)


@tasks_app.command("show")
def tasks_show(
    task: Annotated[str, typer.Argument(help="Task ID.")], workspace: WorkspaceOpt = "."
) -> None:
    """The task's catalog record as JSON."""
    with _open(workspace) as ws:
        try:
            _echo_json(ws.catalog.get_task(task).model_dump(mode="json"))
        except EnvloomError as exc:
            _fail(exc)


@tasks_app.command("run")
def tasks_run(
    task: Annotated[str, typer.Argument(help="Task ID.")],
    profile: Annotated[
        Path | None, typer.Option(help="Target profile YAML/JSON (the model to run).")
    ] = None,
    agent: Annotated[
        str | None, typer.Option(help="Built-in agent instead of a profile: oracle or nop.")
    ] = None,
    n: Annotated[int, typer.Option("-n", min=1, help="Rollouts.")] = 1,
    budget_usd: Annotated[
        float | None, typer.Option(min=0.0, help="Refuse if the upper estimate exceeds this.")
    ] = None,
    force: Annotated[bool, typer.Option(help="Run even if over budget.")] = False,
    workspace: WorkspaceOpt = ".",
) -> None:
    """Run rollouts on one task with the configured runner; prints results as JSONL."""
    if (profile is None) == (agent is None):
        _fail(EnvloomError("pass exactly one of --profile and --agent"))
    if agent is not None and agent not in ("oracle", "nop"):
        _fail(EnvloomError("--agent must be oracle or nop"))
    with _open(workspace) as ws:
        try:
            chosen: TargetProfile | BuiltinAgent = "oracle" if agent == "oracle" else "nop"
            if profile is not None:
                chosen = load_target_profile(profile)
            results = ws.run_task(task, chosen, n=n, budget_usd=budget_usd, force=force)
        except EnvloomError as exc:
            _fail(exc)
    for result in results:
        typer.echo(result.model_dump_json())


families_app = typer.Typer(help="Installed task families and their settings.")
app.add_typer(families_app, name="families")


@families_app.command("list")
def families_list() -> None:
    """Installed families (built-in and entry-point plugins) with their versions."""
    for name in list_families():
        typer.echo(f"{name}\t{get_family(name).version}")


@families_app.command("config")
def families_config(
    name: Annotated[str, typer.Argument(help="Family name.")],
    schema: Annotated[
        bool, typer.Option("--schema", help="Print the JSON Schema instead.")
    ] = False,
    workspace: Annotated[
        str | None,
        typer.Option("--workspace", "-w", help="Show a workspace's effective settings."),
    ] = None,
) -> None:
    """A family's settings: defaults, a workspace's effective values, or the JSON Schema."""
    try:
        model = get_family(name).config_model()
        if schema:
            _echo_json(model.model_json_schema())
        elif workspace is not None:
            with Workspace.open(workspace) as ws:
                _echo_json(dict(ws.family_config(name)))
        else:
            _echo_json(model().model_dump(mode="json"))
    except EnvloomError as exc:
        _fail(exc)


@app.command("describe")
def describe_cmd(
    section: Annotated[
        str | None,
        typer.Argument(help="goals, families, knobs or config (default: everything)."),
    ] = None,
    family: Annotated[list[str] | None, typer.Option(help="Only this family (repeatable).")] = None,
    schema: Annotated[
        bool, typer.Option("--schema", help="Print the JSON Schema of the output instead.")
    ] = False,
    workspace: Annotated[
        str | None,
        typer.Option("--workspace", "-w", help="Include a workspace's effective values."),
    ] = None,
) -> None:
    """Machine-readable descriptions (title, help, type, range, default) as JSON (E-15)."""
    if schema:
        _echo_json(Description.model_json_schema())
        return
    try:
        if workspace is not None:
            with Workspace.open(workspace) as ws:
                desc = describe(ws.config, families=family)
        else:
            desc = describe(families=family)
    except EnvloomError as exc:
        _fail(exc)
    data = desc.model_dump(mode="json")
    if section is None:
        _echo_json(data)
    elif section == "knobs":
        _echo_json({f["name"]: f["knobs"] for f in data["families"]})
    elif section in ("goals", "families", "config"):
        _echo_json(data[section])
    else:
        _fail(EnvloomError(f"unknown section {section!r} (goals, families, knobs, config)"))


# --- reports (docs/11 §5) --------------------------------------------------------------------
# Inputs are JSON/JSONL files until the catalog backend lands; the library functions also accept
# a Catalog (`envloom.reports.*_from_catalog`).

report_app = typer.Typer(help="Render reports (Markdown to stdout, or JSON with --json).")
app.add_typer(report_app, name="report")

OutOpt = Annotated[
    Path | None, typer.Option("--out", help="Also write <stem>.json and <stem>.md into this dir.")
]
JsonOpt = Annotated[bool, typer.Option("--json", help="Print JSON instead of Markdown.")]
WsOpt = Annotated[
    str | None, typer.Option("--workspace", "-w", help="Read from this workspace instead of files.")
]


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
    profiles: Annotated[
        list[Path] | None, typer.Argument(help="RepoProfile JSON/JSONL files (or use -w).")
    ] = None,
    workspace: WsOpt = None,
    out: OutOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Onboarding report of one repo, or a multi-repo summary for several."""
    try:
        if workspace is not None:
            with Workspace.open(workspace) as ws:
                loaded = ws.catalog.list_repos()
        else:
            loaded = [p for path in profiles or [] for p in load_records(path, RepoProfile)]
    except EnvloomError as exc:
        _fail(exc)
    if not loaded:
        _fail(EnvloomError("no repositories: pass profile files or -w <workspace>"))
    if out is not None:
        for profile in loaded:
            write_report_files(out, f"onboarding-{profile.repo_id}", onboarding_report(profile))
    if len(loaded) == 1:
        _emit(onboarding_report(loaded[0]), stem="onboarding", out=out, as_json=as_json)
    else:
        _emit(onboarding_summary(loaded), stem="onboarding_summary", out=out, as_json=as_json)


@report_app.command("assets")
def report_assets(
    units: Annotated[
        list[Path] | None, typer.Argument(help="Unit JSON/JSONL files (or use -w).")
    ] = None,
    repo: Annotated[str | None, typer.Option(help="Only this repo ID.")] = None,
    family: Annotated[str | None, typer.Option(help="Only this family.")] = None,
    workspace: WsOpt = None,
    out: OutOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Asset pool report per (repo, family) found in the unit files or the workspace."""
    try:
        if workspace is not None:
            with Workspace.open(workspace) as ws:
                loaded = ws.catalog.list_units(repo_id=repo, family=family)
        else:
            loaded = [u for path in units or [] for u in load_records(path, Unit)]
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
    workspace: WsOpt = None,
    out: OutOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Workspace summary over repositories and unit pools (files, or a workspace with -w)."""
    try:
        if workspace is not None:
            with Workspace.open(workspace) as ws:
                repos = ws.catalog.list_repos()
                pool = ws.catalog.list_units()
        else:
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
    plan: Annotated[
        str | None,
        typer.Option(
            help="calibrate, generate, session or assets: estimate a planned operation in a "
            "workspace (-w), with time and measured history."
        ),
    ] = None,
    workspace: WsOpt = None,
    out: OutOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Estimate cost (and, with --plan, time). Exits with 1 if over a budget."""
    if plan is not None:
        if plan not in ("calibrate", "generate", "session", "assets"):
            _fail(EnvloomError(f"unknown plan {plan!r}"))
        try:
            with Workspace.open(workspace or ".") as ws:
                estimate = ws.estimate_cost(
                    cast(PlanKind, plan),
                    profile=load_target_profile(profile) if profile else None,
                    n_tasks=tasks or None,
                    rollouts_per_task=rollouts or None,
                    n_units=units,
                    families=family,
                    budget_usd=budget,
                )
        except (EnvloomError, ValueError) as exc:
            _fail(EnvloomError(str(exc)))
        _emit(estimate, stem="cost", out=out, as_json=as_json)
        if estimate.over_budget:
            raise typer.Exit(1)
        return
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


# --- offline calibration (docs/08 §1, §5) -------------------------------------------------------


@app.command("calibrate")
def calibrate_cmd(
    profile: Annotated[Path, typer.Option(help="Target profile YAML/JSON.")],
    budget_usd: Annotated[
        float | None,
        typer.Option(min=0.0, help="Budget in USD (default: calibration.budget_usd)."),
    ] = None,
    preset: Annotated[str | None, typer.Option(help="Calibration preset.")] = None,
    tasks: Annotated[int | None, typer.Option(min=1, help="Tasks to run.")] = None,
    rollouts: Annotated[int | None, typer.Option(min=1, help="Rollouts per task.")] = None,
    family: Annotated[list[str] | None, typer.Option(help="Family (repeatable).")] = None,
    repo: Annotated[list[str] | None, typer.Option(help="Repo ID (repeatable).")] = None,
    run_id: Annotated[str | None, typer.Option(help="Resume this calibration run.")] = None,
    force: Annotated[bool, typer.Option(help="Start even if over budget.")] = False,
    workspace: WorkspaceOpt = ".",
) -> None:
    """Run offline calibration rollouts for a profile and store its ability (blocks)."""
    with _open(workspace) as ws:
        try:
            job = ws.calibrate(
                load_target_profile(profile),
                preset=preset,
                n_tasks=tasks,
                rollouts_per_task=rollouts,
                budget_usd=budget_usd,
                families=family,
                repo_ids=repo,
                run_id=run_id,
                force=force,
            )
            typer.echo(f"calibration job {job.job_id} started", err=True)
            result = job.wait()
        except EnvloomError as exc:
            _fail(exc)
    _echo_json(result)


@app.command("calibrations")
def calibrations_cmd(
    profile_id: Annotated[str | None, typer.Option(help="Only runs of this profile.")] = None,
    workspace: WorkspaceOpt = ".",
) -> None:
    """Finished calibration runs as JSONL (run, profile, status, ability, cost)."""
    with _open(workspace) as ws:
        runs = ws.calibrations(profile_id)
    for run in runs:
        typer.echo(
            json.dumps(
                run.model_dump(
                    mode="json",
                    include={
                        "run_id",
                        "profile_id",
                        "status",
                        "theta_mean",
                        "theta_sd",
                        "n_rollouts",
                        "n_usable",
                        "cost_usd",
                    },
                ),
                sort_keys=True,
            )
        )


# --- batch generation (docs/17 §1, D-34) ----------------------------------------------------------


@app.command("generate")
def generate_cmd(
    profile: Annotated[Path, typer.Option(help="Target profile YAML/JSON.")],
    n: Annotated[int, typer.Option("-n", "--n", min=1, help="Tasks to generate.")],
    budget_usd: Annotated[float | None, typer.Option(min=0.0, help="Budget in USD.")] = None,
    band: Annotated[
        tuple[float, float] | None,
        typer.Option(help="Pass-rate band LO HI (default: teacher.band)."),
    ] = None,
    goal: Annotated[str | None, typer.Option(help="Goal (default: the workspace's).")] = None,
    family: Annotated[list[str] | None, typer.Option(help="Family (repeatable).")] = None,
    rollouts: Annotated[int | None, typer.Option(min=1, help="Rollouts per task.")] = None,
    batch_size: Annotated[int | None, typer.Option(min=1, help="Tasks per round.")] = None,
    margin: Annotated[
        float, typer.Option(min=0.0, max=0.5, help="Band widening for 'confidently in band'.")
    ] = 0.1,
    run_id: Annotated[str | None, typer.Option(help="Resume this generation run.")] = None,
    force: Annotated[bool, typer.Option(help="Start even if over budget.")] = False,
    workspace: WorkspaceOpt = ".",
) -> None:
    """Generate N calibrated tasks inside the band for a fixed profile (blocks; JSON result)."""
    from typing import get_args

    from envloom.config.models import Goal

    if goal is not None and goal not in get_args(Goal):
        raise typer.BadParameter(f"goal must be one of {list(get_args(Goal))}", param_hint="--goal")
    with _open(workspace) as ws:
        try:
            job = ws.generate(
                load_target_profile(profile),
                n,
                band=band,
                goal=cast(Goal, goal) if goal is not None else None,
                families=family,
                budget_usd=budget_usd,
                rollouts_per_task=rollouts,
                batch_size=batch_size,
                margin=margin,
                run_id=run_id,
                force=force,
            )
            typer.echo(f"generation job {job.job_id} started", err=True)
            result = job.wait()
        except EnvloomError as exc:
            _fail(exc)
    _echo_json(result)


# --- online sessions (docs/08 §1.1) ---------------------------------------------------------------

session_app = typer.Typer(help="Online sessions: create, inspect, pause/resume/stop and replay.")
app.add_typer(session_app, name="session")

NameOpt = Annotated[str, typer.Option("--name", help="Session name.")]
ReasonOpt = Annotated[str, typer.Option(help="Reason recorded in the session log.")]


def _status_json(ws: Workspace, name: str) -> None:
    _echo_json(ws.session_status(name).model_dump(mode="json"))


@session_app.command("start")
def session_start(
    name: NameOpt,
    policy_version: Annotated[
        str | None, typer.Option(help="Initial policy version (required to create).")
    ] = None,
    config: Annotated[
        Path | None, typer.Option(help="Session settings YAML merged over the workspace config.")
    ] = None,
    seed: Annotated[int | None, typer.Option(min=0, help="Session seed.")] = None,
    workspace: WorkspaceOpt = ".",
) -> None:
    """Create a session (or resume it: same name), then print its status JSON."""
    with _open(workspace) as ws:
        try:
            with ws.session(
                name, config=config, seed=seed, policy_version=policy_version, background=False
            ):
                pass
            _status_json(ws, name)
        except EnvloomError as exc:
            _fail(exc)


@session_app.command("status")
def session_status(name: NameOpt, workspace: WorkspaceOpt = ".") -> None:
    """Print a session's status JSON (read-only; works while a trainer holds the session)."""
    with _open(workspace) as ws:
        try:
            _status_json(ws, name)
        except EnvloomError as exc:
            _fail(exc)


@session_app.command("list")
def session_list(workspace: WorkspaceOpt = ".") -> None:
    """Sessions of the workspace as JSONL (ID, name, seed, created_at)."""
    from envloom.catalog.base import SessionCatalog

    with _open(workspace) as ws:
        catalog = ws.catalog
        records = catalog.list_sessions() if isinstance(catalog, SessionCatalog) else []
    for record in records:
        typer.echo(json.dumps(record.model_dump(mode="json"), sort_keys=True))


def _control(name: str, workspace: str, action: str, reason: str) -> None:
    with _open(workspace) as ws:
        try:
            with ws.session(name, background=False) as sess:
                getattr(sess, action)(reason)
            _status_json(ws, name)
        except EnvloomError as exc:
            _fail(exc)


@session_app.command("pause")
def session_pause(name: NameOpt, reason: ReasonOpt = "", workspace: WorkspaceOpt = ".") -> None:
    """Stop proposing until ``resume`` (needs the session's lease)."""
    _control(name, workspace, "pause", reason)


@session_app.command("resume")
def session_resume(name: NameOpt, reason: ReasonOpt = "", workspace: WorkspaceOpt = ".") -> None:
    """Propose again after ``pause``."""
    _control(name, workspace, "resume", reason)


@session_app.command("stop")
def session_stop(name: NameOpt, reason: ReasonOpt = "", workspace: WorkspaceOpt = ".") -> None:
    """Stop proposing for good (late reports are still accepted)."""
    _control(name, workspace, "stop", reason)


def _replay(name: str, until_seq: int | None, workspace: str) -> None:
    with _open(workspace) as ws:
        try:
            report = ws.replay_session(name, until_seq=until_seq)
        except EnvloomError as exc:
            _fail(exc)
    _echo_json(report.model_dump(mode="json"))


UntilOpt = Annotated[int | None, typer.Option(min=0, help="Replay events with seq below this.")]


@session_app.command("replay")
def session_replay(
    name: NameOpt, until_seq: UntilOpt = None, workspace: WorkspaceOpt = "."
) -> None:
    """Recompute every decision from the session's event log; exits 2 on a mismatch."""
    _replay(name, until_seq, workspace)


@app.command("replay")
def replay_cmd(
    session: Annotated[str, typer.Option("--session", help="Session name.")],
    until_seq: UntilOpt = None,
    workspace: WorkspaceOpt = ".",
) -> None:
    """Reproduce a session's decisions from its event log (same as ``session replay``)."""
    _replay(session, until_seq, workspace)


# --- HTTP service (docs/08 §3, extra envloom[http]) -----------------------------------------------


@app.command("serve")
def serve_cmd(
    session: Annotated[
        list[str], typer.Option("--session", help="Session name to serve (repeatable).")
    ],
    policy_version: Annotated[
        str | None, typer.Option(help="Initial policy version for sessions that do not exist yet.")
    ] = None,
    host: Annotated[
        str | None, typer.Option(help="Bind address (default session.http.host).")
    ] = None,
    port: Annotated[int | None, typer.Option(help="Port (default session.http.port).")] = None,
    no_auth: Annotated[
        bool, typer.Option("--no-auth", help="Serve without a bearer token (loopback only).")
    ] = False,
    workspace: WorkspaceOpt = ".",
) -> None:
    """Serve sessions over HTTP (propose/report/advance/status/tasks/predict) until interrupted."""
    import os

    try:
        import uvicorn

        from envloom.service.app import create_app
    except ImportError as exc:
        typer.echo(
            f"error: the HTTP service needs the extra: pip install 'envloom[http]' ({exc})",
            err=True,
        )
        raise typer.Exit(2) from exc
    with _open(workspace) as ws:
        http = ws.config.session.http
        bind = host or http.host
        token = os.environ.get(http.token_env)
        if no_auth:
            if bind not in ("127.0.0.1", "localhost", "::1"):
                typer.echo("error: --no-auth is only allowed on a loopback address", err=True)
                raise typer.Exit(2)
            token = None
        elif not token:
            typer.echo(
                f"error: set the bearer token in ${http.token_env} (session.http.token_env) "
                "or pass --no-auth on a loopback address",
                err=True,
            )
            raise typer.Exit(2)
        opened = []
        try:
            for name in session:
                opened.append(ws.session(name, policy_version=policy_version))
            api = create_app(ws, {s.name: s for s in opened}, token=token)
            uvicorn.run(api, host=bind, port=port or http.port, log_level="info")
        except EnvloomError as exc:
            _fail(exc)
        finally:
            for sess in opened:
                sess.close()
