"""Materialization of ``testwrite`` variants into Harbor 0.27.0 tasks (``docs/18`` §3)."""

import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path, PurePosixPath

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
    file_line_range,
    load_indices,
    node_file,
    node_function,
    package_layout,
    read_tree,
    repo_asset_version,
)
from envloom.families._common.units import killing_tests, withhold_tests
from envloom.families.base import MaterializeContext
from envloom.families.testwrite.assets import is_relocatable
from envloom.families.testwrite.config import Scope, TestwriteConfig, TestwriteKnobs
from envloom.families.testwrite.rewrite import REWRITE_LEVELS, RewriteLevel, rewrite_source
from envloom.mutation.base import Mutant
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec

__all__ = ["ScopeTarget", "materialize_testwrite", "scope_target"]

#: What a mutation operator changes, for ``hint_level`` 2.
OPERATOR_BEHAVIORS: dict[str, str] = {
    "cmp_swap": "comparisons and boundary conditions",
    "off_by_one": "boundary values (off-by-one)",
    "bool_swap": "boolean logic",
    "const_change": "constants and default values",
    "negate_cond": "conditional branches",
    "drop_branch": "conditional branches",
    "drop_stmt": "effects of individual statements",
    "swap_args": "argument order",
    "exc_change": "exceptions raised",
    "wrong_return": "return values",
    "iter_change": "iteration order and loop exits",
    "fmt_change": "string formatting",
}


@dataclass(frozen=True, slots=True)
class ScopeTarget:
    """The code a variant's tests must cover: one function, class or module of one file."""

    scope: Scope
    file: str
    name: str | None
    """Qualname (function), class name (class) or ``None`` (module)."""


def _mutant(unit: Unit) -> Mutant:
    return Mutant.model_validate(unit.evidence["mutant"])


def scope_target(units: Sequence[Unit], scope: Scope) -> ScopeTarget:
    """The common scope of ``units``.

    Raises:
        EnvloomError: If the units do not share one function / class / module.
    """
    mutants = [_mutant(u) for u in units]
    files_ = {m.file for m in mutants}
    if len(files_) != 1:
        raise EnvloomError(f"testwrite units span {len(files_)} modules; scope needs one")
    file = next(iter(files_))
    if scope == "module":
        return ScopeTarget("module", file, None)
    if scope == "function":
        names = {m.qualname for m in mutants}
        if len(names) != 1:
            raise EnvloomError("scope=function needs all units in one function")
        return ScopeTarget("function", file, next(iter(names)))
    classes = {m.qualname.split(".")[0] if "." in m.qualname else None for m in mutants}
    if len(classes) != 1 or None in classes:
        raise EnvloomError("scope=class needs all units in methods of one class")
    return ScopeTarget("class", file, next(iter(classes)))


def _scope_lines(target: ScopeTarget, idx: RepoIndices, tree: Tree) -> Iterable[int]:
    if target.scope == "module":
        return range(1, tree[target.file][0].count(b"\n") + 2)
    lines: list[int] = []
    for rec in idx.functions.functions:
        if rec.file != target.file or target.name is None:
            continue
        if rec.qualname == target.name or rec.qualname.startswith(target.name + "."):
            lines.extend(file_line_range(rec))
    return lines


def _import_name(file: str, roots: Sequence[str]) -> str:
    p = PurePosixPath(file)
    for root in sorted(roots, key=len, reverse=True):
        if root != "." and p.is_relative_to(root):
            p = p.relative_to(root)
            break
    parts = list(p.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _describe_scope(target: ScopeTarget, module: str) -> str:
    if target.scope == "module":
        return f"the module `{module}` (`{target.file}`)"
    kind = "function" if target.scope == "function" else "class"
    return f"the {kind} `{target.name}` in `{module}` (`{target.file}`)"


def _instruction(
    target: ScopeTarget,
    module: str,
    units: Sequence[Unit],
    knobs: TestwriteKnobs,
    output_dir: str,
) -> str:
    lines = [
        "# Write tests",
        "",
        f"Write pytest tests for {_describe_scope(target, module)}.",
        "Your tests are graded by how many small behavioral changes of that code they detect.",
        "You never see these changes; strong assertions on observable behavior catch them.",
        "",
        "Requirements:",
        f"- Put your tests in `{output_dir}/`, in files named `test_*.py`. Only that directory "
        "is graded; changes anywhere else are discarded.",
        "- Every test must pass on the current code, otherwise the score is 0.",
        "- Test behavior through the code's interface. Tests that read source files or depend on "
        "comments, docstrings, formatting or local variable names score 0.",
        "- Do not modify library code. Do not add `conftest.py` files (they are removed).",
        "- Keep tests fast and deterministic; there is no network access.",
    ]
    if knobs.visibility == "black_box":
        lines += [
            "",
            f"The implementation of `{target.file}` is not available as source. "
            f"`{target.file}i` lists its signatures and docstrings; the compiled module is "
            "importable, so you can run your tests against it.",
        ]
    mutants = [_mutant(u) for u in units]
    if knobs.hint_level >= 1:
        lines += ["", "Functions under test:"]
        by_fn: dict[str, set[str]] = defaultdict(set)
        for m in mutants:
            by_fn[m.qualname].add(
                OPERATOR_BEHAVIORS.get(m.operator, "effects of individual statements")
            )
        for qualname in sorted(by_fn):
            extra = f": {', '.join(sorted(by_fn[qualname]))}" if knobs.hint_level >= 2 else ""
            lines.append(f"- `{qualname}`{extra}")
    return "\n".join(lines) + "\n"


def _blackbox_stage(image: str, file: str) -> list[str]:
    """Build stage compiling the scope to sourceless bytecode with the image's own Python."""
    return [
        f"FROM {image} AS impl",
        f"RUN (python3 -m compileall -q -b /app/{file} || python -m compileall -q -b /app/{file})",
    ]


def _drop_empty_test_files(tree: Tree, idx: RepoIndices, withheld: set[str]) -> Tree:
    """Delete test files whose every test is withheld (``delete`` entries of the overlay)."""
    by_file: dict[str, set[str]] = defaultdict(set)
    for t in idx.tests_all:
        by_file[node_file(t)].add(t)
    return {rel: v for rel, v in tree.items() if not (rel in by_file and by_file[rel] <= withheld)}


def _oracle_tests(unit: Unit, pristine: Tree) -> list[str]:
    """Killing tests the oracle may relocate (computed for units built without the list)."""
    tests = unit.evidence.get("oracle_tests")
    if isinstance(tests, list):
        return [str(t) for t in tests]
    killing = killing_tests(unit)
    return [t for t in killing if is_relocatable(pristine, t)] or killing


def _oracle_files(units: Sequence[Unit], pristine: Tree, output_dir: str) -> dict[str, bytes]:
    by_file: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for nid in {t for u in units for t in _oracle_tests(u, pristine)}:
        by_file[node_file(nid)].add(node_function(nid))
    out = {}
    for file, funcs in sorted(by_file.items()):
        slug = PurePosixPath(file).with_suffix("").as_posix().replace("/", "_")
        source = cstx.keep_only_tests(pristine[file][0].decode("utf-8"), funcs, file)
        out[f"{output_dir}/test_withheld_{slug}.py"] = source.encode("utf-8")
    return out


def _rewrite_level(units: Sequence[Unit]) -> RewriteLevel:
    levels = {u.evidence.get("rewrite_level") for u in units}
    for level in REWRITE_LEVELS:
        if levels == {level}:
            return level
    raise EnvloomError(f"units disagree on or lack a validated rewrite level: {levels}")


def materialize_testwrite(
    family_name: str,
    family_version: str,
    spec: VariantSpec,
    out_dir: Path,
    ctx: MaterializeContext,
) -> TaskFiles:
    """Build the task tree of ``spec`` and write it to ``out_dir``."""
    cfg = TestwriteConfig.model_validate(dict(ctx.family_config))
    knobs = TestwriteKnobs.model_validate({"pass_threshold": cfg.pass_threshold, **spec.knobs})
    for name, values in cfg.knobs.model_dump().items():
        if getattr(knobs, name) not in values:
            raise EnvloomError(f"knob {name}={getattr(knobs, name)!r} is not enabled")
    if spec.family != family_name or spec.family_version != family_version:
        raise EnvloomError(f"spec {spec.variant_id} is not a {family_name}@{family_version} spec")
    units = ctx.units(spec.unit_ids)
    if not cfg.min_units <= len(units) <= cfg.max_units:
        raise EnvloomError(f"variant has {len(units)} units; allowed {cfg.min_units}..")
    for u in units:
        if u.family != family_name or u.status != "validated" or u.repo_id != spec.repo_id:
            raise EnvloomError(f"unit {u.unit_id} is not a validated {family_name} unit of repo")
    repo = ctx.repo(spec.repo_id)
    if repo_asset_version(repo) != spec.repo_asset_version:
        raise EnvloomError(f"spec {spec.variant_id} targets a different repo asset version")
    target = scope_target(units, knobs.scope)
    idx = load_indices(ctx, spec.repo_id)
    pristine = read_tree(ctx.repo_dir(spec.repo_id))
    packages, roots = package_layout([target.file], pristine)
    module = _import_name(target.file, roots)

    killing = {t for u in units for t in killing_tests(u)}
    withheld = set(idx.tests_hidden) | killing
    if knobs.existing_tests == "partial":
        withheld |= set(idx.covering(target.file, _scope_lines(target, idx, pristine)))
    elif knobs.existing_tests == "none":
        withheld |= set(idx.tests_all)
    verifier_tree = _drop_empty_test_files(withhold_tests(pristine, withheld), idx, withheld)
    agent_tree = dict(verifier_tree)
    placeholder = f"{cfg.output_dir}/README.md"
    agent_tree[placeholder] = (b"Write your tests in this directory (test_*.py).\n", False)
    image = cfg.base_image or ctx.repo_image(spec.repo_id).tag
    stages: list[str] = []
    extra: list[str] = []
    if knobs.visibility == "black_box":
        source = pristine[target.file][0]
        del agent_tree[target.file]
        agent_tree[f"{target.file}i"] = (
            cstx.signature_stubs(source.decode("utf-8"), target.file).encode("utf-8"),
            False,
        )
        stages = _blackbox_stage(image, target.file)
        extra = [f"COPY --from=impl /app/{target.file}c /app/{target.file}c"]
    rav = spec.repo_asset_version
    env_overlay, env_files = build_overlay(
        pristine, agent_tree, base_image=image, repo_asset_version=rav
    )
    ver_overlay, ver_files = build_overlay(
        pristine, verifier_tree, base_image=image, repo_asset_version=rav
    )

    level = _rewrite_level(units)
    rewritten = rewrite_source(pristine[target.file][0].decode("utf-8"), level, target.file)
    mutants = [(_mutant(u), u.unit_id) for u in sorted(units, key=lambda u: u.unit_id)]
    verifier_spec = {
        "schema_version": 1,
        "family": family_name,
        "family_version": family_version,
        "variant_id": spec.variant_id,
        "repo_id": spec.repo_id,
        "reward_mode": cfg.default_mode,
        "infra_error_reward": cfg.infra_error_reward,
        "pass_threshold": knobs.pass_threshold,
        "output_dir": cfg.output_dir,
        "pythonpath": " ".join(roots),
        "packages": packages,
        "artifacts": [cfg.output_dir],
        "per_test_timeout_s": cfg.verifier.per_test_timeout_s,
        "total_timeout_s": cfg.verifier.total_timeout_s,
        "min_mutant_timeout_s": cfg.verifier.min_mutant_timeout_s,
        "fast_clean_run_s": cfg.verifier.fast_clean_run_s,
        "max_workers": cfg.verifier.max_workers,
        "rewrite_files": [target.file],
        "withheld_tests": sorted(killing),
        "units": [
            {
                "unit_id": uid,
                "file": m.file,
                "qualname": m.qualname,
                "operator": m.operator,
                "line_start": m.line_start,
                "line_end": m.line_end,
                "original": m.original,
                "replacement": m.replacement,
            }
            for m, uid in mutants
        ],
    }
    verify = files("envloom.families.testwrite").joinpath("_verify.py").read_text("utf-8")

    task = TaskFiles()
    task.add(
        "task.toml",
        task_toml(
            name=f"envloom/{spec.variant_id}",
            description=f"Write tests that detect held-out mutants of {module} (envloom).",
            keywords=["envloom", family_name],
            metadata={
                "family": family_name,
                "family_version": family_version,
                "repo_id": spec.repo_id,
                "variant_id": spec.variant_id,
            },
            artifacts=[f"/app/{cfg.output_dir}"],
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
    task.add("instruction.md", _instruction(target, module, units, knobs, cfg.output_dir))
    task.add(
        "environment/Dockerfile",
        environment_dockerfile(
            image, overlay_dockerfile_lines(env_overlay), stages=stages, extra=extra
        ),
    )
    add_overlay(task, "environment", env_overlay, env_files)
    task.add("tests/Dockerfile", verifier_dockerfile(image, overlay_dockerfile_lines(ver_overlay)))
    add_overlay(task, "tests", ver_overlay, ver_files)
    task.add("tests/test.sh", test_sh(), executable=True)
    task.add("tests/verify.py", verify)
    task.add("tests/spec.json", json.dumps(verifier_spec, indent=1, sort_keys=True) + "\n")
    task.add(f"tests/rewrite/{target.file}", rewritten)
    task.add("solution/solve.sh", solve_sh(), executable=True)
    for rel, data in _oracle_files(units, pristine, cfg.output_dir).items():
        task.add(f"solution/files/{rel}", data)
    task.write(out_dir)
    return task
