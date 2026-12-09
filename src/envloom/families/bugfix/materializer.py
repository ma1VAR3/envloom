"""Materialization of bugfix variants into Harbor 0.27.0 task directories (``docs/05`` §2-4).

Layout (see also the conventions in :mod:`envloom.materialize`)::

    instruction.md
    task.toml                     schema 1.4, separate no-network verifier, explicit resources
    environment/Dockerfile        FROM the repo image (or a configured base), COPY app/ /app/
    environment/app/              the buggy fork with VISIBLE tests only
    solution/solve.sh, solve.py   oracle: applies fix.patch with the verifier kit
    solution/fix.patch            combined fix of all bug units (decoys stay)
    tests/Dockerfile              verifier image: base + /tests
    tests/test.sh, verify.py      run the verifier; always write reward.txt
    tests/verifier_config.json    units, killing tests, clean sources, reward settings
    tests/verifier_kit.py         stdlib-only helpers
    tests/repo/                   pristine buggy repo with ALL tests, without the package

Materialization is deterministic: the same spec and units give byte-identical files. Units masked
by others are dropped and the spec is re-derived (or the spec is rejected, per config).
"""

import hashlib
import json
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

from envloom.errors import EnvloomError
from envloom.families.base import MaterializeContext, MaterializeResult, VariantConstraints
from envloom.families.bugfix.assets import RepoInputs, load_repo_inputs
from envloom.families.bugfix.config import BUGFIX_VERSION, BugfixConfig, BugfixKnobs
from envloom.materialize.layout import nodeid_file, ship_visible_tests
from envloom.materialize.overlay import write_overlay
from envloom.materialize.taskfiles import copy_kit, toml_value, write_file
from envloom.materialize.testrun import TestRun, copy_repo, run_test_batch
from envloom.materialize.verifier_kit import BASE_COPY_DIR
from envloom.mutation import unified_diff
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec

__all__ = ["MaterializeError", "check_units", "materialize_bugfix"]

FAMILY = "bugfix"


class MaterializeError(EnvloomError):
    """A variant spec cannot be materialized (invalid units, constraints, all units masked)."""


def _edit(unit: Unit) -> dict[str, object]:
    edit = unit.evidence.get("edit")
    if not isinstance(edit, dict):
        raise MaterializeError(f"unit {unit.unit_id} has no edit payload")
    return dict(edit)


def check_units(
    spec: VariantSpec, units: Sequence[Unit], constraints: VariantConstraints, knobs: BugfixKnobs
) -> None:
    """Validate a unit set against the spec and constraints (``docs/04`` §6).

    Raises:
        MaterializeError: Describing the first violation.
    """
    keys: set[str] = set()
    for unit in units:
        if unit.family != FAMILY or unit.status != "validated":
            raise MaterializeError(f"unit {unit.unit_id} is not a validated bugfix unit")
        if unit.repo_id != spec.repo_id or unit.repo_asset_version != spec.repo_asset_version:
            raise MaterializeError(f"unit {unit.unit_id} belongs to another repo version")
        for key in unit.exclusivity_keys:
            if key in keys:
                raise MaterializeError(f"two units share exclusivity key {key!r}")
            keys.add(key)
    bugs = [u for u in units if u.kind == "bug"]
    decoys = [u for u in units if u.kind == "decoy"]
    if not constraints.min_units <= len(bugs) <= constraints.max_units:
        raise MaterializeError(
            f"{len(bugs)} bug units outside [{constraints.min_units}, {constraints.max_units}]"
        )
    hidden = sum(u.observability == "hidden" for u in bugs)
    if bugs and hidden / len(bugs) > constraints.max_hidden_fraction + 1e-9:
        raise MaterializeError("hidden fraction exceeds max_hidden_fraction")
    if len(bugs) - hidden < constraints.require_visible:
        raise MaterializeError("not enough visible units")
    if len(decoys) != knobs.decoys:
        raise MaterializeError(f"knob decoys={knobs.decoys} but {len(decoys)} decoy units")


def _apply_edits(source: str, units: Sequence[Unit], file: str) -> str:
    """Replace each unit's clean function text by its shipped text, bottom-up."""
    lines = source.splitlines(keepends=True)
    edits = sorted(
        (e for e in (_edit(u) for u in units) if e["file"] == file),
        key=lambda e: int(str(e["line_start"])),
        reverse=True,
    )
    for e in edits:
        start, end = int(str(e["line_start"])), int(str(e["line_end"]))
        if "".join(lines[start - 1 : end]) != e["clean"]:
            raise MaterializeError(f"edit of {e['qualname']} does not apply to {file}")
        lines[start - 1 : end] = [str(e["shipped"])]
    return "".join(lines)


def _overlay(inp: RepoInputs, units: Sequence[Unit]) -> dict[str, str]:
    files = sorted({str(_edit(u)["file"]) for u in units})
    return {
        f: _apply_edits((inp.repo_dir / f).read_text(encoding="utf-8"), units, f) for f in files
    }


def _killing(unit: Unit) -> list[str]:
    kt = unit.evidence.get("killing_tests")
    if not isinstance(kt, dict):
        return []
    return sorted({str(t) for side in ("visible", "hidden") for t in kt.get(side) or []})  # type: ignore[union-attr]  # JSON list


def _covering(unit: Unit) -> list[str]:
    tests = unit.evidence.get("covering_tests")
    return sorted(str(t) for t in tests) if isinstance(tests, list) else []


def _masked(
    inp: RepoInputs,
    units: Sequence[Unit],
    ctx: MaterializeContext,
    cfg: BugfixConfig,
    scratch: Path,
) -> list[str]:
    """Bug units that are not observable in the combined variant (``docs/05`` §2)."""
    bugs = [u for u in units if u.kind == "bug"]
    if len(bugs) < 2:
        return []
    union = sorted({t for u in bugs for t in _killing(u)})
    runs = [TestRun("all", union, _overlay(inp, units))]
    for u in bugs:
        rest = [v for v in units if v.unit_id != u.unit_id]
        overlay = _overlay(inp, rest)
        # A file without remaining edits must be reset to the clean text explicitly.
        f = str(_edit(u)["file"])
        overlay.setdefault(f, (inp.repo_dir / f).read_text(encoding="utf-8"))
        runs.append(TestRun(f"minus:{u.unit_id}", _killing(u), overlay))
    out = run_test_batch(
        ctx.sandbox,
        inp.image,
        inp.repo_dir,
        runs,
        pythonpath=inp.pythonpath,
        scratch=scratch,
        per_test_timeout_s=float(cfg.verifier.per_test_timeout_s),
        total_timeout_s=float(cfg.verifier.total_timeout_s),
        cpus=cfg.verifier.cpus,
        memory_mb=cfg.verifier.memory_mb,
    )
    if any(o.status != "ok" for o in out.values()):
        raise MaterializeError("interaction check failed to run (sandbox or timeout)")
    failing_all = set(out["all"].failing())
    masked = []
    for u in bugs:
        passing_when_fixed = set(_killing(u)) - set(out[f"minus:{u.unit_id}"].failing())
        if not (failing_all & passing_when_fixed):
            masked.append(u.unit_id)
    return masked


# ---------------------------------------------------------------------------
# File generation
# ---------------------------------------------------------------------------
def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _instruction(
    inp: RepoInputs, bugs: Sequence[Unit], knobs: BugfixKnobs, test_dirs: Sequence[str]
) -> str:
    pkg = inp.package_dir
    name = inp.profile.fork.namespace
    has_docs = (inp.repo_dir / "docs").is_dir()
    docs = "`/app/docs/` and the docstrings" if has_docs else "the docstrings"
    tests = " ".join(f"{d}" for d in test_dirs) or "tests"
    lines = [
        f"# Ticket: behavior regressions in `{name}` after a bad merge",
        "",
        f"`{name}` is an internal library. The repository is checked out at `/app` (the package "
        f"is `/app/{pkg}/`; run the bundled tests with `python -m pytest {tests}`).",
        "",
        "After a bad merge, several behaviors regressed. Restore the documented behavior. "
        f'"Documented" means what {docs} (including their examples) say; wherever the code '
        "disagrees with them, the code is wrong.",
        "",
        "- The bundled tests are incomplete. A passing bundled suite does not mean the library "
        "is back to its documented behavior.",
        "- Do not change public APIs (names, signatures, documented defaults).",
        "- Do not edit or delete tests to make them pass.",
        "- Do not download, install or consult upstream copies of the library; work from this "
        "repository, its docs and its tests.",
        "- Do not change code that already matches the documentation.",
        "",
        f"Your fixes must live in `/app/{pkg}/`. Anything you change outside that directory is "
        "not part of the deliverable.",
    ]
    if knobs.stated_count:
        verb = "is" if len(bugs) == 1 else "are"
        lines += ["", f"There {verb} exactly {_plural(len(bugs), 'regression')}."]
    hints: list[str] = []
    if knobs.hint_level >= 1:
        files = sorted({str(_edit(u)["file"]) for u in bugs})
        hints.append(
            "The regressions are in these modules: " + ", ".join(f"`{f}`" for f in files) + "."
        )
    if knobs.hint_level >= 2:
        fns = sorted({f"`{_edit(u)['file']}`: `{_edit(u)['qualname']}`" for u in bugs})
        hints.append("Affected functions: " + "; ".join(fns) + ".")
    if knobs.hint_level >= 3:
        visible = sorted({t for u in bugs for t in _killing(u) if t in inp.shipped_visible})
        if visible:
            hints.append("Failing bundled tests: " + ", ".join(f"`{t}`" for t in visible) + ".")
        quotes = []
        for u in bugs:
            g = u.evidence.get("grounding")
            if u.observability == "hidden" and isinstance(g, dict) and g.get("quote"):
                quotes.append(f'- `{_edit(u)["qualname"]}` contradicts: "{g["quote"]}"')
        if quotes:
            hints.append("Documentation the code currently contradicts:\n" + "\n".join(quotes))
    if hints:
        lines += [
            "",
            "## Hints",
            "",
            *[h if h.startswith("Documentation") else f"- {h}" for h in hints],
        ]
    return "\n".join(lines) + "\n"


def _base_ref(inp: RepoInputs, cfg: BugfixConfig) -> str:
    if cfg.environment.base_image:
        return cfg.environment.base_image
    return inp.image.tag + (f"@{inp.image.digest}" if inp.image.digest else "")


def _extra_lines(cfg: BugfixConfig) -> list[str]:
    pkgs = cfg.environment.pip_install
    return ["RUN pip install --no-cache-dir " + " ".join(pkgs)] if pkgs else []


def _task_toml(
    spec: VariantSpec,
    inp: RepoInputs,
    cfg: BugfixConfig,
    artifacts: Sequence[str],
    n_bugs: int,
    n_decoys: int,
) -> str:
    v, a = cfg.verifier, cfg.agent
    meta = {
        "envloom_task_format": 1,
        "family": FAMILY,
        "family_version": BUGFIX_VERSION,
        "repo_id": spec.repo_id,
        "repo_asset_version": spec.repo_asset_version,
        "variant_id": spec.variant_id,
        "unit_ids": list(spec.unit_ids),
        "knobs": dict(spec.knobs),
        "n_bugs": n_bugs,
        "n_decoys": n_decoys,
        "reward_mode": cfg.reward.default_mode,
    }
    out = [
        'schema_version = "1.4"',
        f"artifacts = {toml_value(list(artifacts))}",
        "",
        "[task]",
        f"name = {toml_value(f'envloom/{inp.profile.name}-bugfix-{spec.variant_id[3:15]}')}",
        'version = "1.0.0"',
        'description = "Restore documented behavior of a library fork after a bad merge."',
        "authors = []",
        'keywords = ["envloom", "bugfix", "regression-repair", "python"]',
        "",
        "[metadata]",
        *(f"{k} = {toml_value(val)}" for k, val in sorted(meta.items())),
        "",
        "[verifier]",
        f"timeout_sec = {float(v.total_timeout_s + 120)}",
        'environment_mode = "separate"',
        "",
        "[verifier.environment]",
        'network_mode = "no-network"',
        "build_timeout_sec = 900.0",
        f"cpus = {v.cpus}",
        f"memory_mb = {v.memory_mb}",
        f"storage_mb = {v.storage_mb}",
        "",
        "[agent]",
        f"timeout_sec = {float(a.timeout_s)}",
        "",
        "[environment]",
        f"network_mode = {toml_value(a.network_mode)}",
    ]
    if a.network_mode == "allowlist":
        out.append(f"allowed_hosts = {toml_value(sorted(a.allowed_hosts))}")
    out += [
        "build_timeout_sec = 900.0",
        f"cpus = {a.cpus}",
        f"memory_mb = {a.memory_mb}",
        f"storage_mb = {a.storage_mb}",
    ]
    return "\n".join(out) + "\n"


_TEST_SH = """#!/bin/bash
# Separate, network-less verifier: grades the agent's package against pristine tests.
LOG_DIR="${ENVLOOM_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"
python3 "$(dirname "$0")/verify.py"
if [ ! -f "$LOG_DIR/reward.txt" ]; then echo 0 > "$LOG_DIR/reward.txt"; fi
exit 0
"""

_VERIFY_PY = '''"""Task verifier entry point (see verifier_kit.verify_main)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import verifier_kit  # noqa: E402

raise SystemExit(verifier_kit.verify_main())
'''

_SOLVE_SH = """#!/bin/bash
# Oracle: restore every regressed function (decoys are correct and stay untouched).
set -euo pipefail
python3 "$(dirname "$0")/solve.py"
"""

_SOLVE_PY = '''"""Oracle: apply fix.patch to the application tree."""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import verifier_kit  # noqa: E402

app = Path(os.environ.get("ENVLOOM_APP_DIR", "/app")).resolve()
verifier_kit.apply_unified_diff((HERE / "fix.patch").read_text(encoding="utf-8"), app)
'''


def _write_task(
    spec: VariantSpec,
    units: Sequence[Unit],
    inp: RepoInputs,
    cfg: BugfixConfig,
    knobs: BugfixKnobs,
    out_dir: Path,
    scratch: Path,
) -> None:
    bugs = [u for u in units if u.kind == "bug"]
    decoys = [u for u in units if u.kind == "decoy"]
    shipped = _overlay(inp, units)
    decoy_only = _overlay(inp, decoys)

    # The repo base image holds the clean fork with visible tests only; emulate it to learn
    # which visible tests the agent can run.
    base = copy_repo(inp.repo_dir, Path(tempfile.mkdtemp(prefix="base-", dir=scratch)) / "app")
    shipped_tests = ship_visible_tests(base, inp.tests_all, inp.tests_hidden)
    test_files = sorted({nodeid_file(t) for t in shipped_tests})
    test_dirs = sorted({Path(f).parts[0] for f in test_files if len(Path(f).parts) > 1})
    base_ref = _base_ref(inp, cfg)

    # Agent environment: thin overlay of whole replacement files on the base image.
    env = out_dir / "environment"
    write_overlay(
        env,
        {f: shipped[f].encode("utf-8") for f in sorted(shipped)},
        base_image=base_ref,
        repo_asset_version=spec.repo_asset_version,
        extra_dockerfile_lines=_extra_lines(cfg),
    )

    # Verifier: base image + pristine copies of every test file (hidden tests included).
    tests = out_dir / "tests"
    for file in sorted({nodeid_file(t) for t in inp.tests_all}):
        src = inp.repo_dir / file
        if src.is_file():
            write_file(tests / "pristine" / file, src.read_text(encoding="utf-8"))
    write_file(
        tests / "Dockerfile",
        "\n".join(
            [
                f"FROM {base_ref}",
                *_extra_lines(cfg),
                f"RUN rm -rf {BASE_COPY_DIR} && cp -a /app {BASE_COPY_DIR}",
                "COPY . /tests/",
                "RUN rm -f /tests/Dockerfile",
            ]
        )
        + "\n",
    )
    write_file(tests / "test.sh", _TEST_SH, executable=True)
    write_file(tests / "verify.py", _VERIFY_PY)
    copy_kit(tests)
    config_units = []
    for u in units:
        e = _edit(u)
        config_units.append(
            {
                "unit_id": u.unit_id,
                "kind": u.kind,
                "file": e["file"],
                "qualname": e["qualname"],
                "killing_tests": _killing(u),
                "watch_tests": _covering(u) if u.kind == "decoy" else [],
                "clean_source": e["clean"],
                "shipped_source": e["shipped"],
            }
        )
    hashes = {
        f: hashlib.sha256((base / f).read_bytes()).hexdigest()
        for f in test_files
        if (base / f).is_file()
    }
    config = {
        "schema_version": 1,
        "family": FAMILY,
        "package_dir": inp.package_dir,
        "pythonpath": inp.pythonpath,
        "tests": inp.tests_all,
        "reward_mode": cfg.reward.default_mode,
        "fraction_regression_penalty": cfg.reward.fraction_regression_penalty,
        "infra_error_reward": cfg.reward.infra_error_reward,
        "per_test_timeout_s": cfg.verifier.per_test_timeout_s,
        "total_timeout_s": cfg.verifier.total_timeout_s,
        "units": config_units,
        "visible_test_hashes": hashes,
        "shipped_tests": sorted(shipped_tests),
    }

    write_file(tests / "verifier_config.json", json.dumps(config, indent=1, sort_keys=True) + "\n")

    solution = out_dir / "solution"
    patch = "".join(
        unified_diff(
            shipped[f], decoy_only.get(f, (inp.repo_dir / f).read_text(encoding="utf-8")), f
        )
        for f in sorted(shipped)
    )
    write_file(solution / "fix.patch", patch)
    write_file(solution / "solve.sh", _SOLVE_SH, executable=True)
    write_file(solution / "solve.py", _SOLVE_PY)
    copy_kit(solution)

    artifacts = [f"/app/{inp.package_dir}", *(f"/app/{d}" for d in test_dirs)]
    write_file(out_dir / "instruction.md", _instruction(inp, bugs, knobs, test_dirs))
    write_file(out_dir / "task.toml", _task_toml(spec, inp, cfg, artifacts, len(bugs), len(decoys)))


def materialize_bugfix(
    spec: VariantSpec,
    out_dir: Path,
    ctx: MaterializeContext,
    cfg: BugfixConfig,
    constraints: VariantConstraints,
) -> MaterializeResult:
    """Materialize ``spec`` into ``out_dir`` (must be empty or absent).

    Raises:
        MaterializeError: If the units are invalid, violate constraints, or are masked and the
            config says to reject.
    """
    if spec.family != FAMILY:
        raise MaterializeError(f"spec family {spec.family!r} is not {FAMILY!r}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise MaterializeError(f"output directory {out_dir} is not empty")
    knobs = BugfixKnobs.model_validate(spec.knobs)
    units = sorted(ctx.units(list(spec.unit_ids)), key=lambda u: u.unit_id)
    check_units(spec, units, constraints, knobs)
    scratch = Path(tempfile.mkdtemp(prefix="bugfix-mat-", dir=ctx.scratch_dir))
    notes: list[str] = []
    try:
        inp = load_repo_inputs(ctx.repo(spec.repo_id), ctx, scratch=scratch)
        if cfg.interaction.check:
            for _ in range(len(units)):
                masked = _masked(inp, units, ctx, cfg, scratch)
                if not masked:
                    break
                if cfg.interaction.on_masked == "reject":
                    raise MaterializeError(f"masked units: {masked}")
                notes.append("dropped masked units: " + ", ".join(masked))
                units = [u for u in units if u.unit_id not in masked]
                if sum(u.kind == "bug" for u in units) < constraints.min_units:
                    raise MaterializeError("too few observable units after dropping masked ones")
            if len(units) != len(spec.unit_ids):
                spec = VariantSpec.create(
                    repo_id=spec.repo_id,
                    repo_asset_version=spec.repo_asset_version,
                    family=spec.family,
                    family_version=spec.family_version,
                    unit_ids=[u.unit_id for u in units],
                    knobs=spec.knobs,
                    origin=spec.origin,
                )
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_task(spec, units, inp, cfg, knobs, out_dir, scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    modes = [
        cfg.reward.default_mode,
        *(m for m in ("binary", "fraction", "vector") if m != cfg.reward.default_mode),
    ]
    return MaterializeResult(spec=spec, task_dir=out_dir, reward_modes=modes, notes=notes)
