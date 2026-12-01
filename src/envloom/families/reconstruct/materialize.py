"""Materialization of ``reconstruct`` variants into Harbor 0.27.0 tasks (``docs/19`` §3)."""

import json
from collections import defaultdict
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path

import libcst as cst

from envloom.errors import EnvloomError
from envloom.families._common import cst as cstx
from envloom.families._common.harbor import (
    Resources,
    TaskFiles,
    environment_dockerfile,
    solve_sh,
    task_toml,
    test_sh,
    verifier_dockerfile,
)
from envloom.families._common.overlay import (
    add_overlay,
    build_overlay,
    overlay_dockerfile_lines,
)
from envloom.families._common.repo import (
    RepoIndices,
    Tree,
    is_test_file,
    load_indices,
    node_file,
    package_layout,
    read_tree,
    repo_asset_version,
    suite_root_dirs,
)
from envloom.families._common.units import killing_tests, withhold_tests
from envloom.families.base import MaterializeContext
from envloom.families.reconstruct.config import ReconstructConfig, ReconstructKnobs
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec

__all__ = ["materialize_reconstruct", "stub_tree"]


def _locus(unit: Unit) -> tuple[str, str]:
    if unit.locus is None:
        raise EnvloomError(f"unit {unit.unit_id} has no locus")
    return unit.locus.file, unit.locus.qualname


def stub_tree(
    tree: Tree,
    units: Sequence[Unit],
    knobs: ReconstructKnobs,
) -> Tree:
    """A copy of ``tree`` with every unit stubbed per ``knobs`` (static libcst edit)."""
    by_file: dict[str, list[str]] = defaultdict(list)
    for u in units:
        file, qualname = _locus(u)
        by_file[file].append(qualname)
    out = dict(tree)
    for file, qualnames in sorted(by_file.items()):
        data, executable = tree[file]

        def edit(n: cst.FunctionDef) -> cst.FunctionDef | None:
            return cstx.stub_function(n, knobs.stub_style, keep_docstring=knobs.keep_docstring)

        new = cstx.rewrite_functions(
            data.decode("utf-8"), dict.fromkeys(sorted(qualnames), edit), file
        )
        out[file] = (new.encode("utf-8"), executable)
    return out


def _withheld(
    spec: VariantSpec,
    units: Sequence[Unit],
    idx: RepoIndices,
    knobs: ReconstructKnobs,
    ctx: MaterializeContext,
) -> tuple[set[str], list[str]]:
    """Tests removed from the agent tree, and the shipped killing tests (for hints)."""
    killing = sorted({t for u in units for t in killing_tests(u)})
    withheld = set(idx.tests_hidden)  # the onboarding hidden split never ships (docs/03 §2)
    if knobs.keep_tests_visible == "none":
        withheld.update(killing)
    elif knobs.keep_tests_visible == "partial":
        rng = ctx.rng("materialize", spec.variant_id, "partial_tests")
        visible_killing = [t for t in killing if t not in withheld]
        k = len(visible_killing) // 2
        if k:
            picks = rng.choice(len(visible_killing), size=k, replace=False)
            withheld.update(visible_killing[int(i)] for i in sorted(picks))
    shipped = [t for t in killing if t not in withheld]
    return withheld, shipped


def _instruction(
    units: Sequence[Unit],
    knobs: ReconstructKnobs,
    packages: Sequence[str],
    shipped_tests: Sequence[str],
) -> str:
    n = len(units)
    pkgs = ", ".join(f"`{p}`" for p in packages)
    what = {
        "raise": "their bodies were replaced by `raise NotImplementedError`",
        "pass": "their bodies were replaced by `pass`",
        "delete": (
            "they were deleted entirely, so you must infer their names and signatures from "
            "call sites, tests and documentation"
        ),
    }[knobs.stub_style]
    plural = "function was" if n == 1 else "functions were"
    lines = [
        "# Restore removed functionality",
        "",
        f"{n} {plural} removed from this repository: {what}.",
        "Re-implement them so the repository behaves the way the rest of the codebase expects:",
        "use the surrounding code, call sites, docstrings, tests and documentation.",
        "",
        "Rules:",
        f"- Your changes must live in {pkgs}; changes anywhere else are discarded before grading.",
        "- Only restore the missing functions. Do not change other code, tests or test "
        "configuration.",
        "- Do not consult upstream copies of this code.",
        "- Hidden tests decide the grade; the bundled tests are incomplete.",
    ]
    if knobs.hint_level >= 1:
        lines += ["", "Functions to implement:"]
        for u in sorted(units, key=lambda u: _locus(u)):
            file, qualname = _locus(u)
            lines.append(f"- `{qualname}` in `{file}`")
    if knobs.hint_level >= 2 and shipped_tests:
        lines += ["", "Bundled tests that exercise them:"]
        lines += [f"- `{t}`" for t in shipped_tests]
    return "\n".join(lines) + "\n"


def _graded_tests(units: Sequence[Unit]) -> dict[str, list[str]]:
    """Per unit: killing tests not shared with other units of the variant (else all of them)."""
    sets = {u.unit_id: set(killing_tests(u)) for u in units}
    out = {}
    for uid, ks in sets.items():
        others = set().union(*(v for k, v in sets.items() if k != uid))
        exclusive = ks - others
        out[uid] = sorted(exclusive or ks)
    return out


def materialize_reconstruct(
    family_name: str,
    family_version: str,
    spec: VariantSpec,
    out_dir: Path,
    ctx: MaterializeContext,
) -> TaskFiles:
    """Build the task tree of ``spec`` and write it to ``out_dir``."""
    cfg = ReconstructConfig.model_validate(dict(ctx.family_config))
    knobs = ReconstructKnobs.model_validate(spec.knobs)
    _check_knobs(knobs, cfg)
    if spec.family != family_name or spec.family_version != family_version:
        raise EnvloomError(
            f"spec {spec.variant_id} is for {spec.family}@{spec.family_version}, "
            f"not {family_name}@{family_version}"
        )
    units = ctx.units(spec.unit_ids)
    _check_units(units, spec, cfg, family_name)
    repo = ctx.repo(spec.repo_id)
    if repo_asset_version(repo) != spec.repo_asset_version:
        raise EnvloomError(f"spec {spec.variant_id} targets a different repo asset version")
    idx = load_indices(ctx, spec.repo_id)
    pristine = read_tree(ctx.repo_dir(spec.repo_id))
    unit_files = sorted({_locus(u)[0] for u in units})
    library_files = sorted({r.file for r in idx.functions.functions if not is_test_file(r.file)})
    packages, roots = package_layout(library_files or unit_files, pristine)
    packages = [p for p in packages if any(f == p or f.startswith(p + "/") for f in unit_files)]

    withheld, shipped = _withheld(spec, units, idx, knobs, ctx)
    agent_tree = withhold_tests(stub_tree(pristine, units, knobs), withheld)
    image = cfg.base_image or ctx.repo_image(spec.repo_id).tag
    overlay, overlay_files = build_overlay(
        pristine, agent_tree, base_image=image, repo_asset_version=spec.repo_asset_version
    )
    suite_files = sorted({node_file(t) for t in idx.tests_all if node_file(t) in pristine})
    graded = _graded_tests(units)
    verifier_spec = {
        "schema_version": 1,
        "family": family_name,
        "family_version": family_version,
        "variant_id": spec.variant_id,
        "repo_id": spec.repo_id,
        "reward_mode": cfg.reward.default_mode,
        "infra_error_reward": cfg.reward.infra_error_reward,
        "packages": packages,
        "artifacts": packages,
        "suite_files": suite_files,
        "pythonpath": " ".join(roots),
        "test_paths": suite_root_dirs(idx.tests_all),
        "tests_all": list(idx.tests_all),
        "per_test_timeout_s": cfg.verifier.per_test_timeout_s,
        "total_timeout_s": cfg.verifier.total_timeout_s,
        "units": [
            {
                "unit_id": u.unit_id,
                "file": _locus(u)[0],
                "qualname": _locus(u)[1],
                "killing_tests": killing_tests(u),
                "graded_tests": graded[u.unit_id],
            }
            for u in sorted(units, key=lambda u: u.unit_id)
        ],
    }
    verify = files("envloom.families.reconstruct").joinpath("_verify.py").read_text("utf-8")

    task = TaskFiles()
    task.add(
        "task.toml",
        task_toml(
            name=f"envloom/{spec.variant_id}",
            description=f"Re-implement {len(units)} removed function(s) (envloom reconstruct).",
            keywords=["envloom", family_name],
            metadata={
                "family": family_name,
                "family_version": family_version,
                "repo_id": spec.repo_id,
                "variant_id": spec.variant_id,
            },
            artifacts=[f"/app/{p}" for p in packages],
            agent=Resources(
                cfg.agent.cpus, cfg.agent.memory_mb, cfg.agent.storage_mb, cfg.agent.timeout_s
            ),
            verifier=Resources(
                cfg.verifier.cpus,
                cfg.verifier.memory_mb,
                cfg.verifier.storage_mb,
                cfg.verifier.total_timeout_s + 300.0,
            ),
        ),
    )
    task.add("instruction.md", _instruction(units, knobs, packages, shipped))
    lines = overlay_dockerfile_lines(overlay)
    task.add("environment/Dockerfile", environment_dockerfile(image, lines))
    add_overlay(task, "environment", overlay, overlay_files)
    # The verifier image applies the same stubs, so a deleted artifact is graded as stubbed.
    task.add("tests/Dockerfile", verifier_dockerfile(image, lines))
    add_overlay(task, "tests", overlay, overlay_files)
    task.add("tests/test.sh", test_sh(), executable=True)
    task.add("tests/verify.py", verify)
    task.add("tests/spec.json", json.dumps(verifier_spec, indent=1, sort_keys=True) + "\n")
    for file in suite_files:
        task.add(f"tests/suite/{file}", pristine[file][0])
    for file in unit_files:
        task.add(f"tests/originals/{file}", pristine[file][0])
    task.add("solution/solve.sh", solve_sh(), executable=True)
    for file in unit_files:
        task.add(f"solution/files/{file}", pristine[file][0])
    task.write(out_dir)
    return task


def _check_knobs(knobs: ReconstructKnobs, cfg: ReconstructConfig) -> None:
    for name, values in cfg.knobs.model_dump().items():
        value = getattr(knobs, name)
        if value not in values:
            raise EnvloomError(f"knob {name}={value!r} is not enabled (allowed: {values})")


def _check_units(
    units: Sequence[Unit], spec: VariantSpec, cfg: ReconstructConfig, family_name: str
) -> None:
    c = cfg.constraints
    if not c.min_units <= len(units) <= c.max_units:
        raise EnvloomError(
            f"variant {spec.variant_id} has {len(units)} units; "
            f"allowed {c.min_units}..{c.max_units}"
        )
    keys: set[str] = set()
    per_module: dict[str, int] = defaultdict(int)
    for u in units:
        if u.family != family_name or u.status != "validated" or u.repo_id != spec.repo_id:
            raise EnvloomError(f"unit {u.unit_id} is not a validated {family_name} unit of repo")
        for key in u.exclusivity_keys:
            if key in keys:
                raise EnvloomError(f"units share exclusivity key {key!r}")
            keys.add(key)
        per_module[_locus(u)[0]] += 1
    if c.max_per_module is not None and max(per_module.values(), default=0) > c.max_per_module:
        raise EnvloomError(f"more than {c.max_per_module} units in one module")
