"""Asset building for ``reconstruct``: removable functions with a validated killing set."""

import re
from collections import Counter
from dataclasses import dataclass

import libcst as cst

from envloom.families._common import cst as cstx
from envloom.families._common.pyrun import PytestJob, run_jobs_after_baseline
from envloom.families._common.repo import (
    RepoIndices,
    file_line_range,
    is_test_file,
    load_indices,
    package_layout,
    read_tree,
    repo_asset_version,
)
from envloom.families.base import AssetPoolSummary, BuildContext
from envloom.families.reconstruct.config import ReconstructConfig
from envloom.ids import make_unit_id, sha256_hex
from envloom.schemas.assets import FunctionRecord
from envloom.schemas.repo import RepoProfile
from envloom.schemas.unit import Locus, Provenance, Unit
from envloom.seeding import scope_path

__all__ = ["UNIT_KIND", "build_reconstruct_assets", "function_key"]

UNIT_KIND = "removed_function"
_GENERATED = re.compile(r"@generated|do not edit|auto-?generated", re.IGNORECASE)
_SKIP_DECORATORS = frozenset(
    {"property", "cached_property", "overload", "abstractmethod", "setter", "getter", "deleter"}
)
_CLEAN_JOB = "__clean__"


def function_key(file: str, qualname: str) -> str:
    """Exclusivity key of a function (``docs/19`` §1): its qualname, qualified by file."""
    return f"{file}::{qualname}"


@dataclass(frozen=True, slots=True)
class _Candidate:
    rec: FunctionRecord
    unit_id: str
    body_sha256: str
    covering: tuple[str, ...]
    stubbed_source: str


def _decorator_names(node: cst.FunctionDef) -> set[str]:
    names = set()
    for dec in node.decorators:
        expr = dec.decorator
        if isinstance(expr, cst.Call):
            expr = expr.func
        if isinstance(expr, cst.Attribute):
            names.add(expr.attr.value)
        elif isinstance(expr, cst.Name):
            names.add(expr.value)
    return names


def _static_reason(
    rec: FunctionRecord, node: cst.FunctionDef, source: str, cfg: ReconstructConfig
) -> str | None:
    if is_test_file(rec.file):
        return "test_code"
    if "<locals>" in rec.qualname:
        return "nested"
    if rec.is_dunder and not cfg.include_dunders:
        return "dunder"
    if rec.is_property or _decorator_names(node) & _SKIP_DECORATORS:
        return "property_or_abstract"
    if rec.statements < cfg.constraints.min_body_statements:
        return "trivial_body"
    if cstx.is_delegation(node):
        return "delegation"
    if _GENERATED.search("\n".join(source.splitlines()[:5])):
        return "generated"
    return None


def build_reconstruct_assets(
    family_name: str, family_version: str, repo: RepoProfile, ctx: BuildContext
) -> AssetPoolSummary:
    """Find removable functions of ``repo`` and validate their killing sets in the sandbox.

    A candidate's killing set is the set of non-flaky tests covering its body that pass on the
    clean repository and fail once the body is ``raise NotImplementedError``. Idempotent:
    candidates whose unit already exists (validated or rejected) are not re-run.
    """
    cfg = ReconstructConfig.model_validate(dict(ctx.family_config))
    repo_id = repo.repo_id
    idx = load_indices(ctx, repo_id)
    rav = repo_asset_version(repo)
    tree = read_tree(ctx.repo_dir(repo_id))
    existing = {u.unit_id: u for u in ctx.existing_units(repo_id) if u.family == family_name}
    reasons: Counter[str] = Counter()
    candidates: list[_Candidate] = []
    sources: dict[str, str] = {}

    for rec in sorted(idx.functions.functions, key=lambda r: (r.file, r.line_start, r.qualname)):
        if rec.file not in tree:
            reasons["missing_file"] += 1
            continue
        if rec.file not in sources:
            sources[rec.file] = tree[rec.file][0].decode("utf-8")
        source = sources[rec.file]
        try:
            module = cstx.parse(source, rec.file)
            node = cstx.find_function(module, rec.qualname)
        except cstx.CstError:
            reasons["unparseable"] += 1
            continue
        reason = _static_reason(rec, node, source, cfg)
        if reason is not None:
            reasons[reason] += 1
            continue
        original = cstx.normalize_code(cst.Module(body=[]).code_for_node(node))
        payload = {"file": rec.file, "qualname": rec.qualname, "function": original}
        unit_id = make_unit_id(rav, family_name, payload)
        if unit_id in existing:
            continue
        covering = idx.covering(rec.file, file_line_range(rec))
        if not covering:
            reasons["untested"] += 1
            continue
        stubbed = cstx.rewrite_functions(
            source,
            {rec.qualname: lambda n: cstx.stub_function(n, "raise", keep_docstring=True)},
            rec.file,
        )
        candidates.append(
            _Candidate(rec, unit_id, sha256_hex(original.encode()), tuple(covering), stubbed)
        )

    if cfg.max_functions is not None and len(candidates) > cfg.max_functions:
        rng = ctx.rng("assets", repo_id, family_name, "functions")
        keep = sorted(int(i) for i in rng.choice(len(candidates), cfg.max_functions, replace=False))
        candidates = [candidates[i] for i in keep]
    new_units = _validate(family_name, family_version, repo, rav, idx, tree, candidates, cfg, ctx)
    for u in new_units:
        if u.status == "rejected":
            reasons.update(u.rejection_reasons)
    ctx.save_units(new_units)
    pool = {**existing, **{u.unit_id: u for u in new_units}}
    validated = sum(1 for u in pool.values() if u.status == "validated")
    ctx.logger.info(
        "reconstruct: %s validated, %s new units for %s", validated, len(new_units), repo_id
    )
    return AssetPoolSummary(
        repo_id=repo_id,
        family=family_name,
        family_version=family_version,
        units_validated=validated,
        units_rejected=sum(reasons.values()),
        rejection_reasons=dict(sorted(reasons.items())),
    )


def _validate(
    family_name: str,
    family_version: str,
    repo: RepoProfile,
    rav: str,
    idx: RepoIndices,
    tree: dict[str, tuple[bytes, bool]],
    candidates: list[_Candidate],
    cfg: ReconstructConfig,
    ctx: BuildContext,
) -> list[Unit]:
    if not candidates:
        return []
    library_files = sorted({c.rec.file for c in candidates})
    _, roots = package_layout(library_files, tree)
    all_covering = sorted({t for c in candidates for t in c.covering})
    jobs = [PytestJob(c.unit_id, c.covering, {c.rec.file: c.stubbed_source}) for c in candidates]
    results = run_jobs_after_baseline(
        ctx,
        repo.repo_id,
        tree,
        PytestJob(_CLEAN_JOB, tuple(all_covering)),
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
    seed_path = scope_path("assets", repo.repo_id, family_name)
    units = []
    for c in candidates:
        res = results[c.unit_id]
        rejection: str | None = None
        killing: list[str] = []
        if res.timed_out:
            rejection = "timeout"
        elif not res.ok:
            rejection = "run_error"
        elif res.collection_errors:
            rejection = "import_error"
        else:
            killing = sorted(t for t in res.failed if t in clean_pass)
            if not killing:
                rejection = "not_killed"
        visible = [t for t in killing if t not in idx.tests_hidden]
        hidden = [t for t in killing if t in idx.tests_hidden]
        rec = c.rec
        units.append(
            Unit(
                unit_id=c.unit_id,
                repo_id=repo.repo_id,
                repo_asset_version=rav,
                family=family_name,
                family_version=family_version,
                kind=UNIT_KIND,
                locus=Locus(
                    file=rec.file,
                    qualname=rec.qualname,
                    line_start=rec.line_start,
                    line_end=rec.line_end,
                ),
                exclusivity_keys=[function_key(rec.file, rec.qualname)],
                observability="visible" if visible else "hidden",
                evidence={
                    "killing_tests": {"visible": visible, "hidden": hidden},
                    "covering_tests": len(c.covering),
                    "function_sha256": c.body_sha256,
                    "stub": "raise",
                },
                features={
                    "fn_statements": rec.statements,
                    "fn_complexity": rec.complexity,
                    "fn_callers": rec.call_sites,
                    "fn_internal_apis": rec.internal_apis,
                    "fn_public": rec.public,
                    "fn_is_method": rec.is_method,
                    "has_docstring": rec.has_docstring,
                    "module_depth": rec.file.count("/"),
                    "n_killing": len(killing),
                    "n_killing_visible": len(visible),
                    "n_killing_hidden": len(hidden),
                    "repo_id": repo.repo_id,
                },
                source="other",
                provenance=Provenance(generator="reconstruct.stub_raise", seed_path=seed_path),
                status="rejected" if rejection else "validated",
                rejection_reasons=[rejection] if rejection else [],
            )
        )
    return units
