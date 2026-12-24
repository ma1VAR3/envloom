"""Offline workspace operations: onboarding, asset builds, variant sampling, materialization.

These are the library functions behind :class:`~envloom.workspace.Workspace` methods and the CLI
(``docs/08`` §1-2). Each takes the workspace explicitly, so nothing here holds state.

* :func:`onboard_refs` runs :func:`envloom.onboarding.onboard_repo` for several references.
* :func:`build_family_assets` builds asset pools of accepted repositories and stores pool summaries
  under ``assets/<repo_id>/<family>/pool.json`` (``docs/02`` §3).
* :func:`sample_specs` draws random valid variant specs. It is a stand-in for the teacher
  (``docs/07``, Phase 3), useful to materialize and inspect tasks before any model exists.
* :func:`materialize_spec` materializes one spec, runs the gates, uploads the task directory to
  ``tasks/<task_id>/`` and records the task in the catalog, publishing ``gate_result`` and
  ``materialized`` / ``materialize_failed`` events.
"""

import logging
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from pydantic import JsonValue

from envloom.errors import EnvloomError
from envloom.events.bus import new_event
from envloom.families.base import KNOB_DRIVEN_KINDS, AssetPoolSummary
from envloom.families.registry import get_family, list_families
from envloom.ids import canonical_json
from envloom.jobs.base import JobReporter
from envloom.materialize.pipeline import materialize_variant
from envloom.onboarding import onboard_repo, repo_asset_version
from envloom.onboarding.pipeline import Visibility
from envloom.schemas.events import (
    GateResultEvent,
    GateResultPayload,
    MaterializedEvent,
    MaterializedPayload,
    MaterializeFailedEvent,
    MaterializeFailedPayload,
)
from envloom.schemas.task import Task
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec
from envloom.seeding import make_rng
from envloom.teacher.knobs import KnobSpace

if TYPE_CHECKING:
    from envloom.workspace.core import Workspace

__all__ = [
    "build_family_assets",
    "eligibility",
    "materialize_spec",
    "onboard_refs",
    "pool_key",
    "sample_specs",
]

_log = logging.getLogger(__name__)


def pool_key(repo_id: str, family: str) -> str:
    """Storage key of a pool summary (``docs/02`` §3)."""
    return f"assets/{repo_id}/{family}/pool.json"


# --- onboarding ---------------------------------------------------------------------------------


def onboard_refs(
    ws: "Workspace",
    refs: Sequence[str],
    *,
    visibility: Visibility | None = None,
    parallel: int = 4,
    reporter: JobReporter | None = None,
) -> dict[str, JsonValue]:
    """Onboard ``refs`` (up to ``parallel`` at once) and return ``{repo_ids, failed}``.

    A failing reference does not stop the others; its error message is returned under
    ``failed[ref]``. ``repo_ids`` keeps the order of ``refs``.
    """
    if parallel < 1:
        raise ValueError("parallel must be >= 1")
    done = 0
    total = len(refs)

    def one(ref: str) -> str | EnvloomError:
        nonlocal done
        if reporter is not None and reporter.cancelled:
            return EnvloomError("cancelled")
        try:
            profile = onboard_repo(
                ref,
                storage=ws.storage,
                catalog=ws.catalog,
                sandbox=ws.sandbox,
                config=ws.config,
                visibility=visibility,
                logger=_log,
                llm=ws.llm_for(None) if ws.config.onboarding.llm_env_helper.enabled else None,
            )
        except EnvloomError as exc:
            _log.warning("onboarding %s failed: %s", ref, exc)
            return exc
        finally:
            done += 1
            if reporter is not None:
                reporter.progress(done, total, f"onboarded {ref}")
        return profile.repo_id

    with ThreadPoolExecutor(max_workers=min(parallel, max(total, 1))) as pool:
        results = list(pool.map(one, refs))
    repo_ids: list[JsonValue] = [r for r in results if isinstance(r, str)]
    failed: dict[str, JsonValue] = {
        ref: str(r) for ref, r in zip(refs, results, strict=True) if not isinstance(r, str)
    }
    return {"repo_ids": repo_ids, "failed": failed}


# --- asset pools ----------------------------------------------------------------------------------


def eligibility(ws: "Workspace", repo_id: str) -> dict[str, tuple[bool, str]]:
    """``family -> (eligible, reason)`` for every configured family (``docs/04`` §2)."""
    repo = ws.catalog.get_repo(repo_id)
    installed = set(list_families())
    out: dict[str, tuple[bool, str]] = {}
    for name in sorted(ws.config.families):
        if name not in installed:
            out[name] = (False, "family not installed")
        elif not ws.family_config(name).get("enabled", True):
            out[name] = (False, "family disabled in config")
        else:
            out[name] = get_family(name).eligible(repo)
    return out


def build_family_assets(
    ws: "Workspace",
    families: Sequence[str],
    *,
    repo_ids: Sequence[str] | None = None,
    reporter: JobReporter | None = None,
) -> dict[str, JsonValue]:
    """Build asset pools of ``families`` for accepted repositories (all if ``repo_ids`` is None).

    Ineligible (repo, family) pairs are skipped with their reason. Builds are resumable: families
    skip candidates whose units already exist. Returns ``{pools, skipped}``.
    """
    repos = (
        [ws.catalog.get_repo(r) for r in repo_ids]
        if repo_ids is not None
        else ws.catalog.list_repos(status="accepted")
    )
    if not repos:
        raise EnvloomError("no accepted repositories (run `envloom repos accept <repo_id>`)")
    not_accepted = [r.repo_id for r in repos if r.status != "accepted"]
    if not_accepted:
        raise EnvloomError(
            f"repositories not accepted (run `envloom repos accept`): {not_accepted}"
        )
    plugins = {name: get_family(name) for name in sorted(set(families))}
    pairs = [(repo, name) for repo in sorted(repos, key=lambda r: r.repo_id) for name in plugins]
    pools: list[JsonValue] = []
    skipped: list[JsonValue] = []
    for i, (repo, name) in enumerate(pairs):
        if reporter is not None and reporter.cancelled:
            break
        ok, reason = plugins[name].eligible(repo)
        if not ok:
            skipped.append({"repo_id": repo.repo_id, "family": name, "reason": reason})
        else:
            with ws.context(name) as ctx:
                summary = plugins[name].build_assets(repo, ctx)
            _store_pool(ws, summary)
            pools.append(summary.model_dump(mode="json"))
        if reporter is not None:
            reporter.progress(i + 1, len(pairs), f"{name} assets for {repo.repo_id}")
    return {"pools": pools, "skipped": skipped}


def _store_pool(ws: "Workspace", summary: AssetPoolSummary) -> None:
    body = summary.model_dump(mode="json")
    ws.storage.write_bytes(pool_key(summary.repo_id, summary.family), canonical_json(body))


# --- variants -------------------------------------------------------------------------------------


def sample_specs(
    ws: "Workspace",
    family: str,
    repo_id: str,
    *,
    n: int,
    units_per_task: int = 1,
    seed: int | None = None,
) -> list[VariantSpec]:
    """Up to ``n`` distinct random variant specs with default knobs (a stand-in for the teacher).

    Units are drawn without shared exclusivity keys from the validated pool, excluding
    knob-driven kinds (:data:`KNOB_DRIVEN_KINDS`). Knobs are normalized like the teacher's
    (:meth:`envloom.teacher.KnobSpace.normalize`: every default spelled out), so the difficulty
    model sees each knob's actual value and the same variant has one ID wherever it comes from.
    Deterministic for a given seed (``docs/09``).

    Raises:
        EnvloomError: If the pool has fewer usable units than ``units_per_task``.
    """
    plugin = get_family(family)
    repo = ws.catalog.get_repo(repo_id)
    rav = repo_asset_version(repo)
    constraints = plugin.constraints()
    k = max(units_per_task, constraints.min_units)
    if k > constraints.max_units:
        raise EnvloomError(f"{family} allows at most {constraints.max_units} units per task")
    pool = [
        u
        for u in ws.catalog.list_units(repo_id=repo_id, family=family, status="validated")
        if u.repo_asset_version == rav and u.kind not in KNOB_DRIVEN_KINDS
    ]
    if len(pool) < k:
        raise EnvloomError(
            f"{repo_id} has {len(pool)} usable {family} units; need {k} "
            "(run `envloom assets build`)"
        )
    knobs = KnobSpace(plugin).normalize({}) or {}
    rng = make_rng(ws.config.seed if seed is None else seed, "sample", family, repo_id)
    specs: dict[str, VariantSpec] = {}
    for _ in range(n * 20):
        if len(specs) >= n:
            break
        chosen = _draw(pool, k, rng.permutation(len(pool)).tolist(), constraints.require_visible)
        if chosen is None:
            continue
        hidden = sum(u.observability == "hidden" for u in chosen) / len(chosen)
        if hidden > constraints.max_hidden_fraction:
            continue
        spec = VariantSpec.create(
            repo_id=repo_id,
            repo_asset_version=rav,
            family=family,
            family_version=plugin.version,
            unit_ids=[u.unit_id for u in chosen],
            knobs=knobs,
        )
        specs.setdefault(spec.variant_id, spec)
    return sorted(specs.values(), key=lambda s: s.variant_id)


def _draw(pool: list[Unit], k: int, order: list[int], require_visible: int) -> list[Unit] | None:
    chosen: list[Unit] = []
    keys: set[str] = set()
    for i in order:
        unit = pool[i]
        if keys.intersection(unit.exclusivity_keys):
            continue
        chosen.append(unit)
        keys.update(unit.exclusivity_keys)
        if len(chosen) == k:
            break
    if len(chosen) < k or sum(u.observability == "visible" for u in chosen) < require_visible:
        return None
    return chosen


def materialize_spec(
    ws: "Workspace",
    spec: VariantSpec,
    *,
    run_gates: bool = True,
    check_determinism: bool = True,
) -> Task:
    """Materialize ``spec`` into ``tasks/<task_id>/`` and record it (``docs/04`` §5, ``docs/11``).

    An existing valid task for the same variant is returned without rebuilding (tasks are
    content-addressed). Tasks that fail a gate are stored with status ``invalid``.
    """
    existing = ws.catalog.find_task(spec.variant_id)
    if existing is not None and existing.status == "valid":
        return existing
    plugin = get_family(spec.family)
    started = time.monotonic()
    with ws.context(spec.family) as ctx:
        try:
            outcome = materialize_variant(
                plugin,
                spec,
                ctx,
                ctx.scratch_dir / "tasks",
                run_gates=run_gates,
                check_determinism=check_determinism,
            )
        except EnvloomError as exc:
            ws.events.publish(
                new_event(
                    MaterializeFailedEvent,
                    MaterializeFailedPayload(
                        variant_id=spec.variant_id, failed_gates=[], reason=str(exc)
                    ),
                )
            )
            raise
        task = outcome.task
        ws.storage.upload_dir(outcome.task_dir, task.path)
    ws.catalog.upsert_task(task)
    for gate in task.gates:
        ws.events.publish(
            new_event(
                GateResultEvent,
                GateResultPayload(
                    variant_id=task.variant_id,
                    task_id=task.task_id,
                    family=spec.family,
                    result=gate,
                ),
            )
        )
    if task.status == "valid":
        ws.events.publish(
            new_event(
                MaterializedEvent,
                MaterializedPayload(
                    variant_id=task.variant_id,
                    task_id=task.task_id,
                    gates_summary={g.name: g.passed for g in task.gates},
                    duration_s=time.monotonic() - started,
                ),
            )
        )
    else:
        ws.events.publish(
            new_event(
                MaterializeFailedEvent,
                MaterializeFailedPayload(
                    variant_id=task.variant_id,
                    failed_gates=sorted(g.name for g in task.gates if not g.passed),
                ),
            )
        )
    return task
