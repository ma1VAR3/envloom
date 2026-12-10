"""Asset building for ``testwrite``: held-out mutants killed by at least one existing test."""

import importlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from envloom.errors import EnvloomError
from envloom.families._common.pyrun import PytestJob, PytestJobResult, run_jobs_after_baseline
from envloom.families._common.repo import (
    RepoIndices,
    Tree,
    file_line_range,
    is_test_file,
    load_indices,
    package_layout,
    read_tree,
    repo_asset_version,
)
from envloom.families.base import AssetPoolSummary, BuildContext
from envloom.families.testwrite.config import TestwriteConfig
from envloom.families.testwrite.rewrite import REWRITE_LEVELS, RewriteLevel, rewrite_source
from envloom.ids import make_unit_id
from envloom.mutation.base import Mutant, MutantGenerator, MutationApplyError, apply_mutant
from envloom.schemas.repo import RepoProfile
from envloom.schemas.unit import Locus, Provenance, Unit
from envloom.seeding import scope_path

__all__ = ["DEFAULT_GENERATOR_MODULE", "UNIT_KIND", "build_testwrite_assets", "default_generator"]

UNIT_KIND = "mutant"
DEFAULT_GENERATOR_MODULE = "envloom.mutation.operators"
_CLEAN_JOB = "__clean__"


def default_generator() -> MutantGenerator:
    """The shared libcst mutation operators, imported lazily.

    Raises:
        EnvloomError: If the operators module is not available in this installation.
    """
    try:
        module = importlib.import_module(DEFAULT_GENERATOR_MODULE)
    except ImportError as exc:
        raise EnvloomError(
            f"testwrite needs a mutant generator, but {DEFAULT_GENERATOR_MODULE} is not "
            "available; pass one explicitly: TestwriteFamily(generator=...)"
        ) from exc
    generator: MutantGenerator = module.LibcstMutantGenerator()
    return generator


_LOCATION_DEPENDENT = re.compile(r"__file__|^\s*from\s+\.", re.M)


def is_relocatable(tree: Tree, nodeid: str) -> bool:
    """Whether a test still works when moved into the agent's output directory.

    The oracle solution copies killing tests into ``output_dir``; modules that locate data
    through ``__file__`` or use relative imports break when moved (found on tomlkit).
    """
    entry = tree.get(nodeid.split("::", 1)[0])
    return entry is not None and not _LOCATION_DEPENDENT.search(entry[0].decode("utf-8", "replace"))


def _scope_part(path: str) -> str:
    return path.replace("/", ":")


def _effect(m: Mutant) -> str:
    text = m.original + m.replacement
    if "raise" in text or "exc" in m.operator:
        return "exception"
    if "return" in text:
        return "return_value"
    return "side_effect"


@dataclass(frozen=True, slots=True)
class _Candidate:
    mutant: Mutant
    unit_id: str
    covering: tuple[str, ...]
    mutated: str


def _select(
    mutants: list[Mutant], cfg: TestwriteConfig, ctx: BuildContext, repo_id: str, file: str
) -> list[Mutant]:
    """At most ``max_mutants_per_function`` mutants per function, chosen with a derived RNG."""
    by_fn: dict[str, list[Mutant]] = defaultdict(list)
    for m in mutants:
        by_fn[m.qualname].append(m)
    picked: list[Mutant] = []
    for qualname in sorted(by_fn):
        group = sorted(by_fn[qualname], key=lambda m: (m.line_start, m.operator, m.mutant_id))
        if len(group) > cfg.max_mutants_per_function:
            rng = ctx.rng("assets", repo_id, "testwrite", "select", _scope_part(file), qualname)
            idx = rng.choice(len(group), size=cfg.max_mutants_per_function, replace=False)
            group = [group[int(i)] for i in sorted(idx)]
        picked.extend(group)
    return picked


def build_testwrite_assets(
    family_name: str,
    family_version: str,
    repo: RepoProfile,
    ctx: BuildContext,
    generator: MutantGenerator | None,
) -> AssetPoolSummary:
    """Generate mutants per library file, keep those killed by existing tests (``docs/18`` §1).

    Also validates, per file, a semantics-preserving rewrite on which every covering test still
    passes; units in files without a valid rewrite are rejected (``rewrite_invalid``).
    """
    cfg = TestwriteConfig.model_validate(dict(ctx.family_config))
    gen = generator if generator is not None else default_generator()
    repo_id = repo.repo_id
    idx = load_indices(ctx, repo_id)
    rav = repo_asset_version(repo)
    tree = read_tree(ctx.repo_dir(repo_id))
    existing = {u.unit_id: u for u in ctx.existing_units(repo_id) if u.family == family_name}
    reasons: Counter[str] = Counter()
    by_file: dict[str, list[str]] = defaultdict(list)
    for rec in idx.functions.functions:
        if not is_test_file(rec.file) and "<locals>" not in rec.qualname and rec.file in tree:
            by_file[rec.file].append(rec.qualname)

    if cfg.max_functions is not None:
        pairs = [(f, q) for f in sorted(by_file) for q in sorted(by_file[f])]
        if len(pairs) > cfg.max_functions:
            rng = ctx.rng("assets", repo_id, family_name, "functions")
            keep = sorted(int(i) for i in rng.choice(len(pairs), cfg.max_functions, replace=False))
            by_file = defaultdict(list)
            for i in keep:
                by_file[pairs[i][0]].append(pairs[i][1])

    candidates: list[_Candidate] = []
    for file in sorted(by_file):
        source = tree[file][0].decode("utf-8")
        rng = ctx.rng("assets", repo_id, "testwrite", "mutate", _scope_part(file))
        mutants = gen.generate(
            source, file, operators=cfg.operators, rng=rng, qualnames=sorted(by_file[file])
        )
        for m in _select(mutants, cfg, ctx, repo_id, file):
            payload = {
                "file": m.file,
                "qualname": m.qualname,
                "operator": m.operator,
                "line_start": m.line_start,
                "line_end": m.line_end,
                "original": m.original,
                "replacement": m.replacement,
            }
            unit_id = make_unit_id(rav, family_name, payload)
            if unit_id in existing:
                continue
            try:
                mutated = apply_mutant(source, m)
            except MutationApplyError:
                reasons["does_not_apply"] += 1
                continue
            covering = idx.covering(file, range(m.line_start, m.line_end + 1))
            if not covering:
                fn = idx.function(file, m.qualname)
                covering = idx.covering(file, file_line_range(fn)) if fn else []
            if not covering:
                reasons["uncovered"] += 1
                continue
            candidates.append(_Candidate(m, unit_id, tuple(covering), mutated))

    new_units = _validate(
        family_name, family_version, repo, rav, idx, tree, candidates, cfg, ctx, gen
    )
    for u in new_units:
        reasons.update(u.rejection_reasons)
    ctx.save_units(new_units)
    pool = {**existing, **{u.unit_id: u for u in new_units}}
    validated = sum(1 for u in pool.values() if u.status == "validated")
    ctx.logger.info("testwrite: %s validated mutants for %s", validated, repo_id)
    return AssetPoolSummary(
        repo_id=repo_id,
        family=family_name,
        family_version=family_version,
        units_validated=validated,
        units_rejected=sum(reasons.values()),
        rejection_reasons=dict(sorted(reasons.items())),
    )


def _rewrite_jobs(
    files: list[str], tree: Tree, idx: RepoIndices
) -> tuple[list[PytestJob], dict[str, tuple[str, ...]]]:
    jobs = []
    file_tests: dict[str, tuple[str, ...]] = {}
    for file in files:
        lines = range(1, tree[file][0].count(b"\n") + 2)
        tests = tuple(idx.covering(file, lines))
        file_tests[file] = tests
        if not tests:
            continue
        source = tree[file][0].decode("utf-8")
        for level in REWRITE_LEVELS:
            jobs.append(
                PytestJob(f"rewrite:{level}:{file}", tests, {file: rewrite_source(source, level)})
            )
    return jobs, file_tests


def _rewrite_level(
    file: str,
    tests: tuple[str, ...],
    results: dict[str, PytestJobResult],
    clean_pass: frozenset[str],
) -> RewriteLevel | None:
    for level in REWRITE_LEVELS:
        res = results.get(f"rewrite:{level}:{file}")
        if res is not None and res.ok and not [t for t in res.failed if t in clean_pass]:
            return level
    return None


def _validate(
    family_name: str,
    family_version: str,
    repo: RepoProfile,
    rav: str,
    idx: RepoIndices,
    tree: Tree,
    candidates: list[_Candidate],
    cfg: TestwriteConfig,
    ctx: BuildContext,
    gen: MutantGenerator,
) -> list[Unit]:
    if not candidates:
        return []
    files = sorted({c.mutant.file for c in candidates})
    _, roots = package_layout(files, tree)
    rewrite_jobs, file_tests = _rewrite_jobs(files, tree, idx)
    all_tests = sorted(
        {t for c in candidates for t in c.covering} | {t for ts in file_tests.values() for t in ts}
    )
    jobs = [*rewrite_jobs]
    jobs += [PytestJob(c.unit_id, c.covering, {c.mutant.file: c.mutated}) for c in candidates]
    results = run_jobs_after_baseline(
        ctx,
        repo.repo_id,
        tree,
        PytestJob(_CLEAN_JOB, tuple(all_tests)),
        jobs,
        pythonpath=roots,
        timeout_s=cfg.build_test_timeout_s,
        per_test_cap_s=cfg.verifier.per_test_timeout_s,
        per_test_timeout_s=cfg.build_per_test_timeout_s,
        batch_size=cfg.build_batch_size,
        workers=cfg.build_workers,
        cpus=cfg.verifier.cpus,
        memory_mb=cfg.verifier.memory_mb,
    )
    clean = results[_CLEAN_JOB]
    clean_pass = clean.passed if clean.ok else frozenset()
    levels = {f: _rewrite_level(f, file_tests[f], results, clean_pass) for f in files}
    seed_path = scope_path("assets", repo.repo_id, family_name)
    generator_name = f"{type(gen).__module__}.{type(gen).__qualname__}"
    units = []
    for c in candidates:
        m = c.mutant
        res = results[c.unit_id]
        killing: list[str] = []
        rejection: str | None = None
        if res.timed_out:
            rejection = "timeout"
        elif not res.ok:
            rejection = "run_error"
        elif res.collection_errors:
            rejection = "import_error"
        else:
            killing = sorted(t for t in res.failed if t in clean_pass)
            if not killing:
                rejection = "survived"
            elif levels[m.file] is None:
                rejection = "rewrite_invalid"
            elif not [t for t in killing if is_relocatable(tree, t)]:
                rejection = "oracle_not_relocatable"
        rec = idx.function(m.file, m.qualname)
        visible = [t for t in killing if t not in idx.tests_hidden]
        hidden = [t for t in killing if t in idx.tests_hidden]
        units.append(
            Unit(
                unit_id=c.unit_id,
                repo_id=repo.repo_id,
                repo_asset_version=rav,
                family=family_name,
                family_version=family_version,
                kind=UNIT_KIND,
                locus=Locus(
                    file=m.file,
                    qualname=m.qualname,
                    line_start=m.line_start,
                    line_end=m.line_end,
                ),
                exclusivity_keys=[],
                observability="n/a",
                evidence={
                    "mutant": m.model_dump(mode="json"),
                    "op": m.operator,
                    "killing_tests": {"visible": visible, "hidden": hidden},
                    "oracle_tests": [t for t in killing if is_relocatable(tree, t)],
                    "covering_tests": len(c.covering),
                    "rewrite_level": levels[m.file],
                },
                features={
                    "op": m.operator,
                    "effect": _effect(m),
                    "fn_statements": rec.statements if rec else 0,
                    "fn_complexity": rec.complexity if rec else 1,
                    "fn_public": rec.public if rec else True,
                    "fn_is_method": rec.is_method if rec else False,
                    "n_killing": len(killing),
                    "repo_id": repo.repo_id,
                },
                source="ast_mutation",
                provenance=Provenance(generator=generator_name, seed_path=seed_path),
                status="rejected" if rejection else "validated",
                rejection_reasons=[rejection] if rejection else [],
            )
        )
    return units
