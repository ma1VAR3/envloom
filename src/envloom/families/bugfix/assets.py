"""Asset-pool building for the ``bugfix`` family (``docs/05`` §1).

Per function of the repository's package (in ``(file, line)`` order):

1. enumerate libcst mutants and sample up to ``max_candidates_per_function`` round-robin over
   operators (derived RNG, ``docs/09`` §2);
2. run each candidate's **covering tests** (coverage map) in one sandbox batch; reject timeouts,
   import/collection failures and survivors; record the killing set ``K_u``;
3. classify ``visible``/``hidden`` from the shipped visible tests;
4. ground hidden-only units with two LLM judges (D-17) or reject them at Tier 0;
5. naturalize with an LLM (D-23) and accept only if the naturalized code fails exactly ``K_u``;
6. leak-check and save ``Unit`` records (validated and rejected) through ``ctx.save_units``.

Decoy units (semantics-preserving rewrites that must stay untouched) are built alongside.
Builds are idempotent and resumable: candidates already stored (validated or rejected) are
skipped, keyed by ``evidence.candidate_id``.
"""

import logging
import shutil
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pydantic import JsonValue

from envloom.errors import NotFoundError
from envloom.families.base import AssetPoolSummary, BuildContext, GateContext, MaterializeContext
from envloom.families.bugfix.config import BUGFIX_VERSION, BugfixConfig
from envloom.families.bugfix.llm_roles import (
    Passage,
    find_leak_markers,
    ground_unit,
    naturalize_function,
    parse_docs_index,
    select_passages,
)
from envloom.ids import canonical_json, make_unit_id, sha256_hex
from envloom.materialize.layout import find_package_dir, pythonpath_for, ship_visible_tests
from envloom.materialize.testrun import (
    RunOutcome,
    TestRun,
    copy_repo,
    derived_test_timeout,
    run_test_batch,
)
from envloom.materialize.verifier_kit import text_fingerprint
from envloom.mutation import (
    MISSING_BEHAVIOR_OPERATORS,
    LibcstMutantGenerator,
    Mutant,
    apply_mutant,
    function_span,
    replace_function,
    semantic_rewrite,
    unified_diff,
)
from envloom.onboarding.asset_version import repo_asset_version
from envloom.sandbox.base import ImageRef
from envloom.schemas.assets import CoverageMap, FunctionIndex, FunctionRecord
from envloom.schemas.repo import RepoProfile
from envloom.schemas.unit import Locus, Observability, Provenance, Unit, UnitStatus
from envloom.seeding import scope_path

__all__ = ["RepoInputs", "build_bugfix_assets", "load_repo_inputs", "repo_asset_version"]

FAMILY = "bugfix"
GENERATOR = f"envloom.bugfix@{BUGFIX_VERSION}"


@dataclass(slots=True)
class RepoInputs:
    """Onboarding outputs of one repository, as the family needs them."""

    profile: RepoProfile
    repo_dir: Path
    rav: str
    image: ImageRef
    functions: list[FunctionRecord]
    coverage: CoverageMap
    tests_all: list[str]
    tests_visible: list[str]
    tests_hidden: list[str]
    shipped_visible: set[str]
    package_dir: str
    pythonpath: list[str]
    passages: list[Passage] = field(default_factory=list)


def _lines(path: Path) -> list[str]:
    return sorted(
        {ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    )


def load_repo_inputs(
    repo: RepoProfile,
    ctx: BuildContext | MaterializeContext | GateContext,
    *,
    scratch: Path,
) -> RepoInputs:
    """Read the onboarding artifacts of ``repo`` through the context."""
    repo_id = repo.repo_id
    repo_dir = ctx.repo_dir(repo_id)
    index = FunctionIndex.model_validate_json(
        ctx.repo_asset(repo_id, "function_index").read_text(encoding="utf-8")
    )
    coverage = CoverageMap.model_validate_json(
        ctx.repo_asset(repo_id, "coverage_map").read_text(encoding="utf-8")
    )
    tests_all = _lines(ctx.repo_asset(repo_id, "tests_all"))
    hidden = sorted(set(_lines(ctx.repo_asset(repo_id, "tests_hidden"))) & set(tests_all))
    visible = sorted(set(_lines(ctx.repo_asset(repo_id, "tests_visible"))) & set(tests_all))
    try:
        passages = parse_docs_index(
            ctx.repo_asset(repo_id, "docs_index").read_text(encoding="utf-8")
        )
    except (NotFoundError, FileNotFoundError):
        passages = []
    package_dir = find_package_dir(repo_dir, repo.fork.namespace, [f.file for f in index.functions])
    probe = Path(tempfile.mkdtemp(prefix="ship-", dir=scratch))
    try:
        copy_repo(repo_dir, probe / "repo")
        shipped = ship_visible_tests(probe / "repo", tests_all, hidden)
    finally:
        shutil.rmtree(probe, ignore_errors=True)
    return RepoInputs(
        profile=repo,
        repo_dir=repo_dir,
        rav=repo_asset_version(repo),
        image=ctx.repo_image(repo_id),
        functions=sorted(index.functions, key=lambda f: (f.file, f.line_start, f.qualname)),
        coverage=coverage,
        tests_all=tests_all,
        tests_visible=visible,
        tests_hidden=hidden,
        shipped_visible=shipped & set(visible),
        package_dir=package_dir,
        pythonpath=pythonpath_for(package_dir),
        passages=passages,
    )


def _sample_round_robin(
    mutants: Sequence[Mutant], k: int, rng: np.random.Generator
) -> list[Mutant]:
    """Up to ``k`` mutants, alternating operators in an RNG-chosen order."""
    groups: dict[str, list[Mutant]] = defaultdict(list)
    for m in mutants:
        groups[m.operator].append(m)
    ops = sorted(groups)
    order = [ops[i] for i in rng.permutation(len(ops))]
    queues = {op: [groups[op][i] for i in rng.permutation(len(groups[op]))] for op in ops}
    chosen: list[Mutant] = []
    while len(chosen) < k and any(queues.values()):
        for op in order:
            if queues[op] and len(chosen) < k:
                chosen.append(queues[op].pop(0))
    return chosen


def _scope_file(file: str) -> str:
    return file.replace("/", ":")


@dataclass(slots=True)
class _Candidate:
    """A candidate unit being validated."""

    candidate_id: str
    kind: str
    fn: FunctionRecord
    operator: str
    clean_file: str
    shipped_file: str
    clean_text: str
    shipped_text: str
    span: tuple[int, int]
    mutant: Mutant | None = None
    rewrites: list[str] = field(default_factory=list)
    killing: list[str] = field(default_factory=list)
    covering: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    grounding: dict[str, JsonValue] | None = None
    grounding_kind: str | None = None
    naturalized: bool = False
    llm_calls: list[str] = field(default_factory=list)


def _function_text(source: str, span: tuple[int, int]) -> str:
    return "".join(source.splitlines(keepends=True)[span[0] - 1 : span[1]])


class _Builder:
    def __init__(self, repo: RepoProfile, ctx: BuildContext, cfg: BugfixConfig) -> None:
        self.repo = repo
        self.ctx = ctx
        self.cfg = cfg
        self.log = ctx.logger if ctx.logger else logging.getLogger(__name__)
        self.scratch = Path(tempfile.mkdtemp(prefix="bugfix-assets-", dir=ctx.scratch_dir))
        self.inputs = load_repo_inputs(repo, ctx, scratch=self.scratch)
        self.generator = LibcstMutantGenerator()
        self.clean_failures: set[str] = set()
        self.test_timeout_s = float(
            cfg.assets.build_per_test_timeout_s or cfg.verifier.per_test_timeout_s
        )
        self.hang_threshold_s = float("inf")

    # --- helpers ---
    def _runs(self, runs: Sequence[TestRun]) -> dict[str, RunOutcome]:
        return run_test_batch(
            self.ctx.sandbox,
            self.inputs.image,
            self.inputs.repo_dir,
            runs,
            pythonpath=self.inputs.pythonpath,
            scratch=self.scratch,
            per_test_timeout_s=self.test_timeout_s,
            total_timeout_s=float(self.cfg.assets.batch_timeout_s),
            cpus=self.cfg.verifier.cpus,
            memory_mb=self.cfg.verifier.memory_mb,
        )

    def _functions(self) -> list[FunctionRecord]:
        inp = self.inputs
        pkg = inp.package_dir.rstrip("/") + "/"
        wanted = set(self.cfg.assets.qualnames or [])
        out = []
        for fn in inp.functions:
            if not fn.file.startswith(pkg):
                continue
            if wanted and fn.qualname not in wanted and f"{fn.file}::{fn.qualname}" not in wanted:
                continue
            out.append(fn)
        limit = self.cfg.assets.max_functions
        if limit is not None and len(out) > limit:
            rng = self.ctx.rng("assets", self.repo.repo_id, "functions")
            keep = sorted(int(i) for i in rng.choice(len(out), size=limit, replace=False))
            out = [out[i] for i in keep]
        return out

    def _covering(self, fn: FunctionRecord) -> list[str]:
        lines = range(fn.line_start, fn.line_end + 1)
        tests = set(self.inputs.coverage.tests_for_lines(fn.file, lines))
        return sorted((tests & set(self.inputs.tests_all)) - self.clean_failures)

    def _unit(self, cand: _Candidate, status: UnitStatus, observability: Observability) -> Unit:
        inp = self.inputs
        fn = cand.fn
        payload = {
            "kind": cand.kind,
            "file": fn.file,
            "qualname": fn.qualname,
            "clean": cand.clean_text,
            "shipped": cand.shipped_text,
        }
        visible = sorted(t for t in cand.killing if t in inp.shipped_visible)
        hidden = sorted(t for t in cand.killing if t not in inp.shipped_visible)
        evidence: dict[str, JsonValue] = {
            "candidate_id": cand.candidate_id,
            "op": cand.operator,
            "source": "ast_mutation" if cand.kind == "bug" else "rewrite",
            "edit": {
                "file": fn.file,
                "qualname": fn.qualname,
                "line_start": cand.span[0],
                "line_end": cand.span[1],
                "clean": cand.clean_text,
                "shipped": cand.shipped_text,
            },
            "patch": unified_diff(cand.clean_file, cand.shipped_file, fn.file),
            "fix_patch": unified_diff(cand.shipped_file, cand.clean_file, fn.file),
            "covering_tests": list(cand.covering),
            "clean_function_ast_hash": text_fingerprint(cand.clean_text),
            "shipped_function_ast_hash": text_fingerprint(cand.shipped_text),
        }
        if cand.mutant is not None:
            evidence["mutant"] = cand.mutant.model_dump(mode="json")
        if cand.kind == "bug":
            killing: dict[str, JsonValue] = {"visible": list(visible), "hidden": list(hidden)}
            evidence["killing_tests"] = killing
            evidence["grounding"] = cand.grounding
            evidence["naturalized"] = cand.naturalized
            evidence["equivalence"] = {
                "passed": cand.naturalized,
                "failing_set_hash": sha256_hex(canonical_json(sorted(cand.killing)))[:16],
            }
        else:
            evidence["rewrites"] = list(cand.rewrites)
        features: dict[str, float | int | str | bool] = {
            "op": cand.operator if cand.kind == "bug" else "decoy",
            "observability": observability,
            "fn_loc": fn.line_end - fn.line_start + 1,
            "fn_complexity": fn.complexity,
            "fn_public": fn.public,
            "fn_callers": fn.call_sites,
            "n_killing_visible": len(visible),
            "n_killing_hidden": len(hidden),
            "doc_source": cand.grounding_kind or "none",
            "missing_behavior": cand.operator in MISSING_BEHAVIOR_OPERATORS,
            "naturalized": cand.naturalized,
            "grounded": cand.grounding is not None,
            "repo_id": self.repo.repo_id,
        }
        return Unit(
            unit_id=make_unit_id(inp.rav, FAMILY, payload),
            repo_id=self.repo.repo_id,
            repo_asset_version=inp.rav,
            family=FAMILY,
            family_version=BUGFIX_VERSION,
            kind=cand.kind,
            locus=Locus(
                file=fn.file, qualname=fn.qualname, line_start=cand.span[0], line_end=cand.span[1]
            ),
            exclusivity_keys=[f"fn:{fn.file}::{fn.qualname}"],
            observability=observability,
            evidence=evidence,
            features=features,
            source="ast_mutation" if cand.kind == "bug" else "other",
            provenance=Provenance(
                generator=GENERATOR,
                seed_path=scope_path(
                    "assets", self.repo.repo_id, FAMILY, _scope_file(fn.file), fn.qualname
                ),
                llm_calls=list(cand.llm_calls),
            ),
            status=status,
            rejection_reasons=list(cand.reasons),
        )

    # --- candidate creation ---
    def _bug_candidates(
        self, fn: FunctionRecord, source: str, mutants: list[Mutant]
    ) -> list[_Candidate]:
        span = function_span(source, fn.qualname)
        if span is None:
            return []
        clean_text = _function_text(source, span)
        rng = self.ctx.rng("assets", self.repo.repo_id, "mutate", _scope_file(fn.file), fn.qualname)
        chosen = _sample_round_robin(mutants, self.cfg.assets.max_candidates_per_function, rng)
        out = []
        for m in sorted(chosen, key=lambda m: (m.line_start, m.operator, m.mutant_id)):
            shipped_file = apply_mutant(source, m)
            new_span = function_span(shipped_file, fn.qualname)
            if new_span is None:
                continue
            out.append(
                _Candidate(
                    candidate_id=m.mutant_id,
                    kind="bug",
                    fn=fn,
                    operator=m.operator,
                    clean_file=source,
                    shipped_file=shipped_file,
                    clean_text=clean_text,
                    shipped_text=_function_text(shipped_file, new_span),
                    span=span,
                    mutant=m,
                )
            )
        return out

    def _decoy_candidate(self, fn: FunctionRecord, source: str) -> _Candidate | None:
        span = function_span(source, fn.qualname)
        if span is None:
            return None
        result = semantic_rewrite(
            source, qualnames=[fn.qualname], rewrites=("invert_if", "mirror_compare")
        )
        if not result.applied:
            result = semantic_rewrite(source, qualnames=[fn.qualname])
        if not result.applied:
            return None
        new_span = function_span(result.source, fn.qualname)
        if new_span is None:
            return None
        shipped_text = _function_text(result.source, new_span)
        cid = "d-" + sha256_hex(canonical_json([fn.file, fn.qualname, shipped_text]))[:12]
        return _Candidate(
            candidate_id=cid,
            kind="decoy",
            fn=fn,
            operator="decoy",
            clean_file=source,
            shipped_file=result.source,
            clean_text=_function_text(source, span),
            shipped_text=shipped_text,
            span=span,
            rewrites=sorted({a.rewrite for a in result.applied}),
        )

    # --- validation steps ---
    def _ground(self, cand: _Candidate) -> bool:
        cfg = self.cfg
        llm = self.ctx.llm
        if llm is None or not cfg.llm.grounding_judges.enabled:
            # Tier 0: hidden-only units cannot be grounded (D-17).
            if cfg.allow_ungrounded_hidden:
                return True
            cand.reasons.append("ungrounded_hidden")
            return False
        passages = select_passages(
            self.inputs.passages,
            cand.fn.qualname,
            cand.clean_text,
            cand.fn.file,
            cfg.llm.grounding_judges.max_passages,
        )
        result = ground_unit(
            llm,
            cfg.llm.grounding_judges,
            file=cand.fn.file,
            qualname=cand.fn.qualname,
            clean_text=cand.clean_text,
            shipped_text=cand.shipped_text,
            passages=passages,
            seed_path=scope_path("assets", self.repo.repo_id, FAMILY, "ground", cand.candidate_id),
        )
        cand.llm_calls.extend(result.llm_calls)
        if result.verified:
            cand.grounding = result.evidence()  # type: ignore[assignment]  # JSON-compatible dict
            cand.grounding_kind = result.kind
            return True
        if cfg.allow_ungrounded_hidden:
            return True
        cand.reasons.append(f"grounding_failed:{result.reason}")
        return False

    def _naturalize(self, cands: list[_Candidate]) -> None:
        """Naturalize accepted bug candidates in place (one test batch for all of them)."""
        cfg = self.cfg
        llm = self.ctx.llm
        if llm is None or not cfg.naturalize.enabled or not cfg.llm.naturalize.enabled:
            return
        proposals: dict[str, tuple[_Candidate, str, str]] = {}
        for cand in cands:
            text, key, reason = naturalize_function(
                llm,
                cfg.llm.naturalize,
                file=cand.fn.file,
                qualname=cand.fn.qualname,
                clean_text=cand.clean_text,
                shipped_text=cand.shipped_text,
                seed_path=scope_path(
                    "assets", self.repo.repo_id, FAMILY, "naturalize", cand.candidate_id
                ),
            )
            cand.llm_calls.append(key)
            if text is None:
                cand.reasons.append(f"naturalize_rejected:{reason}")
                continue
            try:
                new_file = replace_function(cand.shipped_file, cand.fn.qualname, text)
            except Exception:  # any failure to splice means the proposal is unusable
                cand.reasons.append("naturalize_rejected:splice")
                continue
            proposals[cand.candidate_id] = (cand, new_file, text)
        runs = [
            TestRun(f"nat:{cid}", c.covering, {c.fn.file: new_file})
            for cid, (c, new_file, _) in sorted(proposals.items())
        ]
        outcomes = self._runs(runs)
        for cid, (cand, new_file, text) in sorted(proposals.items()):
            out = outcomes[f"nat:{cid}"]
            if (
                out.status == "ok"
                and not out.import_failure
                and out.failing() == sorted(cand.killing)
            ):
                cand.shipped_file = new_file
                cand.shipped_text = text
                cand.naturalized = True
                cand.reasons = [r for r in cand.reasons if not r.startswith("naturalize_rejected")]
            else:
                cand.reasons.append("naturalize_rejected:not_equivalent")

    # --- main loop ---
    def build(self) -> AssetPoolSummary:
        inp = self.inputs
        cfg = self.cfg
        existing = [
            u for u in self.ctx.existing_units(self.repo.repo_id) if u.repo_asset_version == inp.rav
        ]
        seen = {str(u.evidence.get("candidate_id")) for u in existing}
        validated_per_fn: Counter[str] = Counter(
            u.locus.qualname
            for u in existing
            if u.status == "validated" and u.kind == "bug" and u.locus
        )
        self._baseline()
        sources: dict[str, str] = {}
        mutants_by_file: dict[str, list[Mutant]] = {}
        new_units: list[Unit] = []
        for fn in self._functions():
            covering = self._covering(fn)
            if not covering:
                continue
            if fn.file not in sources:
                sources[fn.file] = (inp.repo_dir / fn.file).read_text(encoding="utf-8")
                mutants_by_file[fn.file] = self.generator.generate(
                    sources[fn.file],
                    fn.file,
                    operators=cfg.operators,
                    rng=self.ctx.rng("assets", self.repo.repo_id, "generate"),
                    qualnames=[f.qualname for f in inp.functions if f.file == fn.file],
                )
            source = sources[fn.file]
            mutants = [m for m in mutants_by_file[fn.file] if m.qualname == fn.qualname]
            cands = [
                c for c in self._bug_candidates(fn, source, mutants) if c.candidate_id not in seen
            ]
            decoy = self._decoy_candidate(fn, source) if cfg.assets.decoys else None
            if decoy is not None and decoy.candidate_id in seen:
                decoy = None
            if not cands and decoy is None:
                continue
            for c in [*cands, *([decoy] if decoy else [])]:
                c.covering = covering
            units = self._validate_function(fn, cands, decoy, validated_per_fn)
            new_units.extend(units)
            if units:
                self.ctx.save_units(units)
        all_units = existing + new_units
        reasons: Counter[str] = Counter()
        for u in all_units:
            if u.status == "rejected":
                reasons.update(r.split(":", 1)[0] for r in u.rejection_reasons[:1])
        shutil.rmtree(self.scratch, ignore_errors=True)
        return AssetPoolSummary(
            repo_id=self.repo.repo_id,
            family=FAMILY,
            family_version=BUGFIX_VERSION,
            units_validated=sum(u.status == "validated" for u in all_units),
            units_rejected=sum(u.status == "rejected" for u in all_units),
            rejection_reasons=dict(sorted(reasons.items())),
        )

    def _baseline(self) -> None:
        """Tests failing on clean code (environment drift) never count as killing tests."""
        out = self._runs([TestRun("clean", self.inputs.tests_all)])["clean"]
        if out.status != "ok":
            self.log.warning("clean baseline run failed (%s); trusting onboarding", out.status)
            return
        self.clean_failures = set(out.failing())
        if self.clean_failures:
            self.log.warning("%d tests fail on clean code; excluded", len(self.clean_failures))
        a = self.cfg.assets
        if a.build_per_test_timeout_s is None:
            # The whole clean suite bounds every single clean test, so a covering subset that
            # needs several times as long under a mutant is (almost surely) a hang.
            self.test_timeout_s = derived_test_timeout(
                out.duration_s,
                self.cfg.verifier.per_test_timeout_s,
                factor=a.build_timeout_factor,
                minimum_s=a.build_timeout_min_s,
            )
            self.log.info("build-time per-test timeout %.1f s", self.test_timeout_s)
        # A failing covering run at least this long contains a timed-out test. The second term
        # keeps slow but legitimate subsets of a large suite from being misread as hangs.
        self.hang_threshold_s = max(self.test_timeout_s, a.build_timeout_factor * out.duration_s)

    def _validate_function(
        self,
        fn: FunctionRecord,
        cands: list[_Candidate],
        decoy: _Candidate | None,
        validated_per_fn: Counter[str],
    ) -> list[Unit]:
        runs = [TestRun(c.candidate_id, c.covering, {fn.file: c.shipped_file}) for c in cands]
        if decoy is not None:
            runs.append(TestRun(decoy.candidate_id, decoy.covering, {fn.file: decoy.shipped_file}))
        outcomes = self._runs(runs)
        units: list[Unit] = []
        accepted: list[_Candidate] = []
        for cand in cands:
            out = outcomes[cand.candidate_id]
            if out.status == "infra" or out.status == "no_junit":
                self.log.warning(
                    "infra failure testing %s (%s); will retry next build: %s",
                    cand.candidate_id,
                    out.status,
                    out.tail[-500:],
                )
                continue
            if out.status == "timeout" or (
                out.failing() and out.duration_s >= self.hang_threshold_s
            ):
                # A per-test timeout reports the test as failed; a hang is not a valid kill.
                cand.reasons.append("timeout")
            elif out.import_failure:
                cand.reasons.append("import_error")
            elif not out.failing():
                cand.reasons.append("not_killed")
            else:
                cand.killing = out.failing()
            markers = find_leak_markers(cand.clean_text, cand.shipped_text)
            if markers:
                cand.reasons.append("leak_marker")
            if cand.reasons:
                units.append(self._unit(cand, "rejected", "n/a"))
                continue
            obs: Observability = (
                "visible"
                if any(t in self.inputs.shipped_visible for t in cand.killing)
                else "hidden"
            )
            if obs == "hidden" and not self._ground(cand):
                units.append(self._unit(cand, "rejected", obs))
                continue
            accepted.append(cand)
        self._naturalize(accepted)
        for cand in accepted:
            obs = (
                "visible"
                if any(t in self.inputs.shipped_visible for t in cand.killing)
                else "hidden"
            )
            if not cand.naturalized and any(
                r.startswith("naturalize_rejected") for r in cand.reasons
            ):
                if not self.cfg.naturalize.keep_raw_on_fail:
                    units.append(self._unit(cand, "rejected", obs))
                    continue
                cand.reasons = []
            if validated_per_fn[fn.qualname] >= self.cfg.assets.max_units_per_function:
                cand.reasons.append("function_quota")
                units.append(self._unit(cand, "rejected", obs))
                continue
            validated_per_fn[fn.qualname] += 1
            units.append(self._unit(cand, "validated", obs))
        if decoy is not None:
            out = outcomes[decoy.candidate_id]
            if out.status in ("infra", "no_junit"):
                return units
            if out.status != "ok" or out.import_failure or out.failing():
                decoy.reasons.append("decoy_not_equivalent")
                units.append(self._unit(decoy, "rejected", "n/a"))
            else:
                units.append(self._unit(decoy, "validated", "n/a"))
        return units


def build_bugfix_assets(
    repo: RepoProfile, ctx: BuildContext, cfg: BugfixConfig
) -> AssetPoolSummary:
    """Build (or resume building) the bugfix asset pool of ``repo``."""
    return _Builder(repo, ctx, cfg).build()
