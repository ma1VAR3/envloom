"""The deterministic core of a session: state, decisions and how each logged event applies.

Everything a session decides is a pure function of (frozen config and context, seed, event-log
prefix) (``docs/09`` §1). The :class:`SessionEngine` holds the difficulty model, the teacher and the
session's own bookkeeping (:class:`EngineState`) and changes them **only** through :meth:`apply`,
one logged event at a time. The live session (:mod:`envloom.session.core`) produces events and
applies them; resume and replay apply logged events and, for decisions (``proposal``,
``batch_delivered``), recompute them and check they match byte for byte.

Derived events (``budget_exhausted``, ``snapshot``, ``note``) are informational: applying them
changes nothing, because the event that caused them already did.
"""

import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from pydantic import JsonValue

from envloom.config.models import EnvloomConfig, TeacherConfig
from envloom.difficulty.base import Prediction
from envloom.difficulty.irt import IrtModel
from envloom.errors import NotFoundError, ReplayMismatchError
from envloom.ids import canonical_json
from envloom.schemas.events import (
    BatchDeliveredEvent,
    BatchDeliveredPayload,
    BudgetExhaustedPayload,
    DeliveredTask,
    Event,
    ExplorationAdjustedPayload,
    HoldoutProbeRequestedEvent,
    MaterializedEvent,
    MaterializeFailedEvent,
    PolicyAdvancedEvent,
    ProposalEvent,
    ProposalPayload,
    RolloutsReportedEvent,
    SessionStateChangedEvent,
    TeacherSettingsChangedEvent,
)
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.session import (
    AbilityStatus,
    BudgetStatus,
    CalibrationStatus,
    CountsStatus,
    CoverageStatus,
    GroupStatus,
    HoldoutStatus,
    SessionState,
)
from envloom.schemas.variant import VariantSpec
from envloom.seeding import derive_seed, make_rng, scope_path
from envloom.session.context import ContextManifest, WorkspaceTeacherContext
from envloom.teacher.base import Candidate, Proposal, ProposalRequest, TeacherFactory

__all__ = [
    "ENGINE_STATE_FORMAT",
    "LEARN_FROM_EVAL_ONLY",
    "EngineState",
    "SessionEngine",
    "model_results",
]

_log = logging.getLogger(__name__)

#: Whether the difficulty model learns from eval-only (held-out probe) rollouts [DEFAULT: no].
#: The teacher's overfitting detector measures the train/holdout gap as the offset of probe outcomes
#: from predictions that know nothing about the held-out repos and modules. A model that learned
#: from probes absorbs that offset into its repo offsets (docs/06 §2.3) at every round, even with
#: predictions stored before each observation (tested at integration: the measured gap stayed near
#: zero while the true gap grew to 1.4 logits). Recorded as a deviation in docs/06 §2.4.
LEARN_FROM_EVAL_ONLY = False


def model_results(results: Sequence[RolloutResult]) -> list[RolloutResult]:
    """The reported results the difficulty model learns from (see :data:`LEARN_FROM_EVAL_ONLY`)."""
    return [r for r in results if LEARN_FROM_EVAL_ONLY or not r.is_eval_only]


#: Format tag of :meth:`EngineState.to_json`.
ENGINE_STATE_FORMAT = "envloom-session-state-1"

_COUNTERS = (
    "proposals",
    "tasks_delivered",
    "substitutions",
    "empty_slots",
    "rollouts",
    "learning_rollouts",
    "infra_errors",
    "eval_only",
    "duplicates",
    "materialized",
    "materialize_failed",
    "probes_delivered",
)


@dataclass(slots=True)
class EngineState:
    """Session bookkeeping that is not model or teacher state (snapshotted as JSON)."""

    lifecycle: str = "active"
    """``active``, ``paused`` or ``stopped`` (set by ``session_state_changed``)."""
    reason: str = ""
    budget_exhausted: str | None = None
    policy_version: str | None = None
    versions: list[str] = field(default_factory=list)
    train_steps: int = 0
    teacher: dict[str, JsonValue] = field(default_factory=dict)
    specs: dict[str, VariantSpec] = field(default_factory=dict)
    """Every task the session knows: task ID -> spec."""
    variant_task: dict[str, str] = field(default_factory=dict)
    """Built variants: variant ID -> task ID."""
    archive: dict[str, str] = field(default_factory=dict)
    """Archive (initial + delivered): variant ID -> task ID."""
    ready: dict[str, str] = field(default_factory=dict)
    """Prefetched and not yet delivered: variant ID -> task ID."""
    failed: set[str] = field(default_factory=set)
    pending_probes: list[Candidate] = field(default_factory=list)
    probe_tasks: set[str] = field(default_factory=set)
    group_size_of: dict[str, int] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=lambda: dict.fromkeys(_COUNTERS, 0))
    cost_usd: float = 0.0
    delivered_by_repo: dict[str, int] = field(default_factory=dict)
    delivered_by_family: dict[str, int] = field(default_factory=dict)
    units_seen: set[str] = field(default_factory=set)
    distinct_tasks: set[str] = field(default_factory=set)
    seen_rollouts: set[str] = field(default_factory=set)
    rollouts_by_version: dict[str, int] = field(default_factory=dict)
    open_groups: dict[str, list[float]] = field(default_factory=dict)
    """group_id -> [count, reward sum, min, max, target size]."""
    groups: dict[str, int] = field(
        default_factory=lambda: {"completed": 0, "zero_variance": 0, "all_pass": 0, "all_fail": 0}
    )
    calibration: dict[str, list[float]] = field(default_factory=dict)
    """name -> [n, predicted sum, observed sum]; names ``all``, ``train``, ``holdout``,
    ``v:<policy_version>``."""
    last_snapshot_seq: int | None = None

    def to_json(self) -> dict[str, JsonValue]:
        """JSON form with every collection in sorted order (canonical)."""
        return {
            "format": ENGINE_STATE_FORMAT,
            "lifecycle": self.lifecycle,
            "reason": self.reason,
            "budget_exhausted": self.budget_exhausted,
            "policy_version": self.policy_version,
            "versions": list[JsonValue](self.versions),
            "train_steps": self.train_steps,
            "teacher": self.teacher,
            "specs": {k: v.model_dump(mode="json") for k, v in sorted(self.specs.items())},
            "variant_task": dict(sorted(self.variant_task.items())),
            "archive": dict(sorted(self.archive.items())),
            "ready": dict(sorted(self.ready.items())),
            "failed": list[JsonValue](sorted(self.failed)),
            "pending_probes": [c.model_dump(mode="json") for c in self.pending_probes],
            "probe_tasks": list[JsonValue](sorted(self.probe_tasks)),
            "group_size_of": dict(sorted(self.group_size_of.items())),
            "counters": dict(sorted(self.counters.items())),
            "cost_usd": self.cost_usd,
            "delivered_by_repo": dict(sorted(self.delivered_by_repo.items())),
            "delivered_by_family": dict(sorted(self.delivered_by_family.items())),
            "units_seen": list[JsonValue](sorted(self.units_seen)),
            "distinct_tasks": list[JsonValue](sorted(self.distinct_tasks)),
            "seen_rollouts": list[JsonValue](sorted(self.seen_rollouts)),
            "rollouts_by_version": dict(sorted(self.rollouts_by_version.items())),
            "open_groups": {k: list(v) for k, v in sorted(self.open_groups.items())},
            "groups": dict(sorted(self.groups.items())),
            "calibration": {k: list(v) for k, v in sorted(self.calibration.items())},
            "last_snapshot_seq": self.last_snapshot_seq,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "EngineState":
        """Inverse of :meth:`to_json`.

        Raises:
            ValueError: If the format tag is unknown.
        """
        if data.get("format") != ENGINE_STATE_FORMAT:
            raise ValueError(f"unsupported session state format {data.get('format')!r}")
        return cls(
            lifecycle=str(data["lifecycle"]),
            reason=str(data["reason"]),
            budget_exhausted=data["budget_exhausted"],
            policy_version=data["policy_version"],
            versions=list(data["versions"]),
            train_steps=int(data["train_steps"]),
            teacher=dict(data["teacher"]),
            specs={k: VariantSpec.model_validate(v) for k, v in data["specs"].items()},
            variant_task=dict(data["variant_task"]),
            archive=dict(data["archive"]),
            ready=dict(data["ready"]),
            failed=set(data["failed"]),
            pending_probes=[Candidate.model_validate(c) for c in data["pending_probes"]],
            probe_tasks=set(data["probe_tasks"]),
            group_size_of={k: int(v) for k, v in data["group_size_of"].items()},
            counters={k: int(v) for k, v in data["counters"].items()},
            cost_usd=float(data["cost_usd"]),
            delivered_by_repo={k: int(v) for k, v in data["delivered_by_repo"].items()},
            delivered_by_family={k: int(v) for k, v in data["delivered_by_family"].items()},
            units_seen=set(data["units_seen"]),
            distinct_tasks=set(data["distinct_tasks"]),
            seen_rollouts=set(data["seen_rollouts"]),
            rollouts_by_version={k: int(v) for k, v in data["rollouts_by_version"].items()},
            open_groups={k: [float(x) for x in v] for k, v in data["open_groups"].items()},
            groups={k: int(v) for k, v in data["groups"].items()},
            calibration={k: [float(x) for x in v] for k, v in data["calibration"].items()},
            last_snapshot_seq=data["last_snapshot_seq"],
        )


def _ability_prior(metadata: Mapping[str, JsonValue]) -> tuple[float | None, float | None]:
    """``metadata["ability_prior"] = [mean, sd]`` of a chain-starting ``policy_advanced``."""
    prior = metadata.get("ability_prior")
    if isinstance(prior, list) and len(prior) == 2:
        mean, sd = prior
        if isinstance(mean, int | float) and isinstance(sd, int | float) and sd > 0:
            return float(mean), float(sd)
    return None, None


def _payload_bytes(payload: Any) -> bytes:
    return canonical_json(payload.model_dump(mode="json"))


class SessionEngine:
    """Model, teacher and bookkeeping of one session; changed only by :meth:`apply`.

    Args:
        ws_context: The teacher context factory input: a callable building the
            :class:`WorkspaceTeacherContext` from the engine's accessors.
        session_id: The session.
        seed: Session seed (all decision RNGs derive from it, ``docs/09`` §2).
        config: Frozen effective configuration.
        manifest: Frozen teacher view.
        model: The session's difficulty model (fresh or restored).
        teacher_factory: Builds the teacher.
        archive_specs: Specs of the manifest's archive tasks (task ID -> spec).
    """

    def __init__(
        self,
        *,
        ws_context: Callable[["SessionEngine"], WorkspaceTeacherContext],
        session_id: str,
        seed: int,
        config: EnvloomConfig,
        manifest: ContextManifest,
        model: IrtModel,
        teacher_factory: TeacherFactory,
        archive_specs: Mapping[str, VariantSpec],
    ) -> None:
        self.session_id = session_id
        self.seed = seed
        self.config = config
        self.manifest = manifest
        self.model = model
        self.state = EngineState(teacher=config.teacher.model_dump(mode="json"))
        self._teacher_cfg = config.teacher
        for task_id, spec in sorted(archive_specs.items()):
            self.state.specs[task_id] = spec
            self.state.variant_task[spec.variant_id] = task_id
            self.state.archive[spec.variant_id] = task_id
        self._training = frozenset(manifest.training_repos)
        self._holdout = frozenset(manifest.holdout_repos)
        self.ctx = ws_context(self)
        self.teacher = teacher_factory(self.ctx, self._teacher_cfg, derive_seed(seed, "teacher"))
        self._last_proposal: Proposal | None = None
        self.adjustments: list[ExplorationAdjustedPayload] = []

    # ------------------------------------------------------------------ accessors
    @property
    def teacher_config(self) -> TeacherConfig:
        """Current teacher settings (initial config plus logged changes)."""
        return self._teacher_cfg

    @property
    def session_state(self) -> SessionState:
        """Effective lifecycle state: stopped > exhausted > paused > active."""
        st = self.state
        if st.lifecycle == "stopped":
            return "stopped"
        if st.budget_exhausted is not None:
            return "exhausted"
        return "paused" if st.lifecycle == "paused" else "active"

    def archive_candidates(self) -> list[Candidate]:
        """Archive tasks as ``reuse`` candidates (specs as stored), sorted by variant ID.

        Includes materialized held-out probe tasks, so the teacher can look its probes up; it
        never proposes holdout repos for training, and deliveries skip them too.
        """
        return [
            Candidate(spec=self.state.specs[task_id], kind="reuse", task_id=task_id)
            for _, task_id in sorted(self.state.archive.items())
        ]

    def ready_candidates(self) -> list[Candidate]:
        """Prefetched, undelivered tasks as ``new_variant`` candidates, sorted by variant ID."""
        return [
            Candidate(spec=self.state.specs[task_id], kind="new_variant", task_id=task_id)
            for _, task_id in sorted(self.state.ready.items())
        ]

    def spec_of(self, task_id: str) -> VariantSpec:
        """Spec of a task known to the session, else rebuilt from the catalog.

        Raises:
            NotFoundError: If the task is unknown.
        """
        spec = self.state.specs.get(task_id)
        return spec if spec is not None else self.ctx.spec_for_task(task_id)

    def task_of(self, candidate: Candidate) -> str | None:
        """The built task of a candidate known to this session, if any (log-derived only)."""
        if candidate.task_id is not None and candidate.task_id in self.state.specs:
            return candidate.task_id
        if candidate.spec.variant_id in self.state.failed:
            return None
        return self.state.variant_task.get(candidate.spec.variant_id)

    # ------------------------------------------------------------------ decisions
    def request(self, n: int) -> ProposalRequest:
        """The next proposal request (IDs count proposals: ``q-<k>``)."""
        k = self.state.counters["proposals"]
        assert self.state.policy_version is not None
        return ProposalRequest(
            request_id=f"q-{k:08d}", n=n, policy_version=self.state.policy_version
        )

    def propose(self, request: ProposalRequest) -> tuple[Proposal, ProposalPayload]:
        """Ask the teacher (mutates its exposure state) and build the ``proposal`` payload."""
        k = int(request.request_id.removeprefix("q-"))
        scope = ("teacher", "proposal", str(k))
        proposal = self.teacher.propose(request, self.model, make_rng(self.seed, *scope))
        payload = ProposalPayload(
            request_id=request.request_id,
            n=request.n,
            policy_version=request.policy_version,
            candidates=list(proposal.scored),
            selected=[c.spec.variant_id for c in proposal.selected],
            rng_path=proposal.rng_path or scope_path(*scope),
            eval_probes=[c.spec.variant_id for c in proposal.eval_probes],
        )
        return proposal, payload

    def plan_delivery(self, proposal: Proposal) -> list[DeliveredTask]:
        """Tasks for a proposal: selected ones that are built, else substitutes (``docs/07`` §7).

        A selected spec that is not built (or failed) is replaced by the best built candidate
        among the teacher's scored ones (highest score first), then by ready tasks, then by the
        archive, never repeating a task within the batch. Uses log-derived state only.
        """
        gs = self._teacher_cfg.group_size
        used: set[str] = set()
        out: list[DeliveredTask] = []
        subs = self._substitutes(proposal)
        for cand in proposal.selected:
            task_id = self.task_of(cand)
            # A held-out task (now visible in the archive) is never delivered for training.
            if cand.spec.repo_id not in self._training:
                task_id = None
            if task_id is not None and task_id not in used:
                used.add(task_id)
                out.append(
                    DeliveredTask(task_id=task_id, variant_id=cand.spec.variant_id, group_size=gs)
                )
                continue
            sub = next(((v, t) for v, t in subs if t not in used), None)
            if sub is not None:
                used.add(sub[1])
                out.append(
                    DeliveredTask(
                        task_id=sub[1],
                        variant_id=sub[0],
                        group_size=gs,
                        substituted_for=cand.spec.variant_id,
                    )
                )
        return out

    def _substitutes(self, proposal: Proposal) -> list[tuple[str, str]]:
        st = self.state
        out: list[tuple[str, str]] = []
        seen: set[str] = set()
        ranked = sorted(proposal.scored, key=lambda c: (-c.score, c.variant_id))
        for rec in ranked:
            task_id = (
                rec.task_id if rec.task_id in st.specs else st.variant_task.get(rec.variant_id)
            )
            if task_id is None or rec.variant_id in st.failed or task_id in seen:
                continue
            if st.specs[task_id].repo_id in self._training:
                seen.add(task_id)
                out.append((rec.variant_id, task_id))
        for pool in (st.ready, st.archive):
            for variant_id, task_id in sorted(pool.items()):
                if task_id not in seen and st.specs[task_id].repo_id in self._training:
                    seen.add(task_id)
                    out.append((variant_id, task_id))
        return out

    # ------------------------------------------------------------------ events
    def apply(self, event: Event, *, proposal: Proposal | None = None, verify: bool = True) -> None:
        """Apply one logged event.

        Args:
            event: The event.
            proposal: For ``proposal`` events in live mode: the teacher's answer that produced it
                (otherwise the proposal is recomputed and checked against the log).
            verify: Recompute ``batch_delivered`` decisions and check them against the log.

        Raises:
            ReplayMismatchError: If a recomputed decision differs from the logged one.
        """
        st = self.state
        if isinstance(event, PolicyAdvancedEvent):
            p = event.payload
            if p.parent_version is None:
                mean, sd = _ability_prior(p.metadata)
                self.model.advance(
                    p.policy_version, 0, new_chain=True, prior_mean=mean, prior_sd=sd
                )
            else:
                self.model.advance(p.policy_version, p.train_steps_since_prev, p.parent_version)
            self.teacher.advance(p.policy_version, p.train_steps_since_prev, self.model)
            self._drain_adjustments()
            if p.policy_version not in st.versions:
                st.versions.append(p.policy_version)
            st.policy_version = p.policy_version
            st.train_steps += p.train_steps_since_prev
        elif isinstance(event, ProposalEvent):
            self._apply_proposal(event, proposal)
        elif isinstance(event, BatchDeliveredEvent):
            self._apply_delivery(event.payload, verify=verify)
        elif isinstance(event, MaterializedEvent):
            m = event.payload
            spec = m.spec if m.spec is not None else self.ctx.spec_for_task(m.task_id)
            st.specs[m.task_id] = spec
            st.variant_task[m.variant_id] = m.task_id
            st.failed.discard(m.variant_id)
            if spec.repo_id in self._training:
                if m.variant_id not in st.archive:
                    st.ready[m.variant_id] = m.task_id
            else:  # held-out probe tasks: visible to the teacher through the archive
                st.archive[m.variant_id] = m.task_id
            st.counters["materialized"] += 1
        elif isinstance(event, MaterializeFailedEvent):
            st.failed.add(event.payload.variant_id)
            st.ready.pop(event.payload.variant_id, None)
            st.counters["materialize_failed"] += 1
        elif isinstance(event, RolloutsReportedEvent):
            self._apply_report(event.payload.results, len(event.payload.duplicates))
        elif isinstance(event, HoldoutProbeRequestedEvent):
            st.pending_probes = []
            for task_id in event.payload.task_ids:
                st.probe_tasks.add(task_id)
                st.group_size_of[task_id] = self._teacher_cfg.group_size
            st.counters["probes_delivered"] += len(event.payload.task_ids)
        elif isinstance(event, TeacherSettingsChangedEvent):
            cfg = TeacherConfig.model_validate(event.payload.teacher)
            self._teacher_cfg = cfg
            st.teacher = cfg.model_dump(mode="json")
            self.teacher.update_settings(cfg)
        elif isinstance(event, SessionStateChangedEvent):
            st.lifecycle = event.payload.state
            st.reason = event.payload.reason
        elif event.type == "snapshot":
            st.last_snapshot_seq = event.seq
        # session_started, budget_exhausted, note and workspace events: informational.

    def _apply_proposal(self, event: ProposalEvent, proposal: Proposal | None) -> None:
        if proposal is None:
            request = ProposalRequest(
                request_id=event.payload.request_id,
                n=event.payload.n,
                policy_version=event.payload.policy_version,
            )
            proposal, payload = self.propose(request)
            if _payload_bytes(payload) != _payload_bytes(event.payload):
                raise ReplayMismatchError(
                    f"session {self.session_id}: proposal {request.request_id} (seq {event.seq}) "
                    "differs from the logged one"
                )
        st = self.state
        st.counters["proposals"] += 1
        pending = {c.spec.variant_id for c in st.pending_probes}
        for cand in proposal.eval_probes:
            if cand.spec.variant_id not in pending:
                pending.add(cand.spec.variant_id)
                st.pending_probes.append(cand)
        self._last_proposal = proposal
        self._drain_adjustments()

    def _apply_delivery(self, payload: BatchDeliveredPayload, *, verify: bool) -> None:
        if verify:
            if self._last_proposal is None or self._last_proposal.request_id != payload.request_id:
                raise ReplayMismatchError(f"delivery of {payload.request_id} without its proposal")
            planned = self.plan_delivery(self._last_proposal)
            if [canonical_json(t.model_dump(mode="json")) for t in planned] != [
                canonical_json(t.model_dump(mode="json")) for t in payload.tasks
            ]:
                raise ReplayMismatchError(
                    f"session {self.session_id}: delivery of {payload.request_id} differs from "
                    "the logged one"
                )
        st = self.state
        selected = (
            {c.spec.variant_id: c.spec for c in self._last_proposal.selected}
            if self._last_proposal is not None
            else {}
        )
        for item in payload.tasks:
            spec = st.specs[item.task_id]
            replaced = selected.get(item.substituted_for or "")
            if replaced is not None:
                self.teacher.substituted(replaced, spec)
            st.archive[spec.variant_id] = item.task_id
            st.ready.pop(spec.variant_id, None)
            st.group_size_of[item.task_id] = item.group_size
            st.counters["tasks_delivered"] += 1
            st.counters["substitutions"] += item.substituted_for is not None
            st.delivered_by_repo[spec.repo_id] = st.delivered_by_repo.get(spec.repo_id, 0) + 1
            st.delivered_by_family[spec.family] = st.delivered_by_family.get(spec.family, 0) + 1
            st.units_seen.update(spec.unit_ids)
            st.distinct_tasks.add(item.task_id)
        st.counters["empty_slots"] += max(payload.requested - len(payload.tasks), 0)
        self._last_proposal = None

    def _apply_report(self, results: Sequence[RolloutResult], duplicates: int) -> None:
        st = self.state
        st.counters["duplicates"] += duplicates
        specs = {r.task_id: self.spec_of(r.task_id) for r in results}
        for spec_task, spec in sorted(specs.items()):
            st.specs.setdefault(spec_task, spec)
        usable = [r for r in results if r.usable_for_learning]
        # Predictions before learning from the batch: one per (variant, policy version).
        preds: dict[tuple[str, str], Prediction] = {}
        for r in usable:
            key = (r.task_id, r.policy_version)
            if r.reward is not None and key not in preds:
                preds[key] = self.model.predict(specs[r.task_id], r.policy_version)
        for r in results:
            st.seen_rollouts.add(r.rollout_id)
            st.counters["rollouts"] += 1
            st.rollouts_by_version[r.policy_version] = (
                st.rollouts_by_version.get(r.policy_version, 0) + 1
            )
            if r.usage.cost_usd is not None:
                st.cost_usd += r.usage.cost_usd
            if r.is_eval_only:
                st.counters["eval_only"] += 1
            if not r.usable_for_learning:
                st.counters["infra_errors"] += 1
                continue
            st.counters["learning_rollouts"] += 1
            if r.reward is None:
                continue
            pred = preds[(r.task_id, r.policy_version)].reward_mean
            split = "holdout" if r.is_eval_only else "train"
            for name in ("all", split, f"v:{r.policy_version}"):
                acc = st.calibration.setdefault(name, [0.0, 0.0, 0.0])
                acc[0] += 1
                acc[1] += pred
                acc[2] += r.reward
            if r.group_id is not None and not r.is_eval_only:
                self._group(r)
        self.model.observe(model_results(results), specs)
        self.teacher.observe(usable, self.model)
        self._drain_adjustments()
        self._check_budgets()

    def _group(self, r: RolloutResult) -> None:
        st = self.state
        assert r.group_id is not None and r.reward is not None
        size = st.group_size_of.get(r.task_id, self._teacher_cfg.group_size)
        acc = st.open_groups.setdefault(r.group_id, [0.0, 0.0, r.reward, r.reward, float(size)])
        acc[0] += 1
        acc[1] += r.reward
        acc[2] = min(acc[2], r.reward)
        acc[3] = max(acc[3], r.reward)
        if acc[0] >= acc[4]:
            del st.open_groups[r.group_id]
            st.groups["completed"] += 1
            if acc[2] == acc[3]:
                st.groups["zero_variance"] += 1
                if acc[2] >= 1.0:
                    st.groups["all_pass"] += 1
                elif acc[3] <= 0.0:
                    st.groups["all_fail"] += 1

    def _check_budgets(self) -> None:
        st = self.state
        if st.budget_exhausted is not None:
            return
        budgets = self.config.session.budgets
        if budgets.max_rollouts is not None and st.counters["rollouts"] >= budgets.max_rollouts:
            st.budget_exhausted = "max_rollouts"
        elif budgets.max_cost_usd is not None and st.cost_usd >= budgets.max_cost_usd:
            st.budget_exhausted = "max_cost_usd"

    def _drain_adjustments(self) -> None:
        # Exploration adjustments made by the teacher's overfitting detector, logged as
        # ``exploration_adjusted``. They are derived from teacher state, so replay drains (and
        # discards) them at the same points.
        self.adjustments.extend(self.teacher.drain_adjustments())

    def take_adjustments(self) -> list[ExplorationAdjustedPayload]:
        """Exploration adjustments drained from the teacher since the last call."""
        out, self.adjustments = self.adjustments, []
        return out

    def teacher_diagnostics(self) -> dict[str, JsonValue] | None:
        """The teacher's ``diagnostics()`` (theta_train, theta_holdout, gap, ...) or ``None``."""
        diagnostics = self.teacher.diagnostics()
        if not diagnostics:
            return None
        return cast(dict[str, JsonValue], json.loads(canonical_json(diagnostics)))

    def budget_payload(self) -> BudgetExhaustedPayload | None:
        """The ``budget_exhausted`` payload if a budget is used up."""
        budgets = self.config.session.budgets
        if self.state.budget_exhausted == "max_rollouts" and budgets.max_rollouts is not None:
            return BudgetExhaustedPayload(
                budget="max_rollouts",
                limit=float(budgets.max_rollouts),
                used=float(self.state.counters["rollouts"]),
            )
        if self.state.budget_exhausted == "max_cost_usd" and budgets.max_cost_usd is not None:
            return BudgetExhaustedPayload(
                budget="max_cost_usd", limit=budgets.max_cost_usd, used=self.state.cost_usd
            )
        return None

    # ------------------------------------------------------------------ snapshots
    def snapshot_body(self, next_seq: int) -> dict[str, JsonValue]:
        """Everything needed to continue from event ``next_seq`` (``docs/09`` §6).

        No RNG positions are stored: every decision RNG is derived from the seed and a scope that
        names the decision (``("teacher", "proposal", k)``), so none carries state.
        """
        return {
            "format": "envloom-session-snapshot-1",
            "session_id": self.session_id,
            "next_seq": next_seq,
            "core": self.state.to_json(),
            "model": self.model.state_dict(),
            "teacher": self.teacher.state_dict(),
        }

    def load_snapshot(self, body: Mapping[str, Any]) -> int:
        """Restore a :meth:`snapshot_body`; returns its ``next_seq``.

        Raises:
            ValueError: If the snapshot belongs to another session or has an unknown format.
        """
        if body.get("format") != "envloom-session-snapshot-1":
            raise ValueError(f"unsupported snapshot format {body.get('format')!r}")
        if body.get("session_id") != self.session_id:
            raise ValueError("snapshot belongs to another session")
        self.state = EngineState.from_json(cast(Mapping[str, Any], body["core"]))
        self._teacher_cfg = TeacherConfig.model_validate(self.state.teacher)
        self.model.load_state_dict(cast(Mapping[str, JsonValue], body["model"]))
        self.teacher.load_state_dict(cast(Mapping[str, JsonValue], body["teacher"]))
        return int(body["next_seq"])

    def state_digest(self) -> str:
        """SHA-256 over the canonical snapshot body (used to compare replayed and live state)."""
        import hashlib

        return hashlib.sha256(canonical_json(self.snapshot_body(0))).hexdigest()

    # ------------------------------------------------------------------ status parts
    def ability(self) -> AbilityStatus:
        """Posterior ability of the current version with a 90% interval."""
        version = self.state.policy_version or ""
        mean, sd = self.model.ability(version)
        return AbilityStatus(
            policy_version=version, mean=mean, sd=sd, ci90=(mean - 1.645 * sd, mean + 1.645 * sd)
        )

    def calibration(self, name: str) -> CalibrationStatus:
        """Predicted versus observed mean reward of an accumulator."""
        acc = self.state.calibration.get(name)
        if not acc or acc[0] == 0:
            return CalibrationStatus(n=0)
        return CalibrationStatus(
            n=int(acc[0]), predicted_mean=acc[1] / acc[0], observed_mean=acc[2] / acc[0]
        )

    def groups_status(self) -> GroupStatus:
        """Completed groups and the zero-variance share."""
        g = self.state.groups
        done = g["completed"]
        return GroupStatus(
            completed=done,
            zero_variance=g["zero_variance"],
            zero_variance_share=g["zero_variance"] / done if done else None,
            all_pass=g["all_pass"],
            all_fail=g["all_fail"],
        )

    def coverage_status(self) -> CoverageStatus:
        """Spread of delivered tasks."""
        st = self.state
        total = sum(st.delivered_by_repo.values())

        def share(d: Mapping[str, int]) -> dict[str, float]:
            return {k: v / total for k, v in sorted(d.items())} if total else {}

        return CoverageStatus(
            training_repos=len(self.manifest.training_repos),
            repos_used=len(st.delivered_by_repo),
            units_seen=len(st.units_seen),
            tasks_delivered=len(st.distinct_tasks),
            repo_share=share(st.delivered_by_repo),
            family_share=share(st.delivered_by_family),
        )

    def holdout_status(self) -> HoldoutStatus:
        """Probes and the train/holdout residual gap."""
        train, hold = self.calibration("train"), self.calibration("holdout")
        gap = None
        if train.n and hold.n:
            assert train.observed_mean is not None and train.predicted_mean is not None
            assert hold.observed_mean is not None and hold.predicted_mean is not None
            gap = (train.observed_mean - train.predicted_mean) - (
                hold.observed_mean - hold.predicted_mean
            )
        return HoldoutStatus(
            holdout_repos=len(self.manifest.holdout_repos),
            probes_pending=len(self.state.pending_probes),
            probes_delivered=self.state.counters["probes_delivered"],
            train=train,
            holdout=hold,
            gap=gap,
        )

    def counts_status(self) -> CountsStatus:
        """Running counters."""
        c = self.state.counters
        return CountsStatus(
            proposals=c["proposals"],
            tasks_delivered=c["tasks_delivered"],
            substitutions=c["substitutions"],
            empty_slots=c["empty_slots"],
            rollouts=c["rollouts"],
            learning_rollouts=c["learning_rollouts"],
            infra_errors=c["infra_errors"],
            eval_only=c["eval_only"],
            duplicates=c["duplicates"],
            cost_usd=self.state.cost_usd if math.isfinite(self.state.cost_usd) else 0.0,
            materialized=c["materialized"],
            materialize_failed=c["materialize_failed"],
            policy_versions=len(self.state.versions),
            train_steps=self.state.train_steps,
        )

    def budget_status(self) -> BudgetStatus:
        """Budgets and which one is exhausted."""
        b = self.config.session.budgets
        exhausted = self.state.budget_exhausted
        return BudgetStatus(
            max_rollouts=b.max_rollouts,
            max_cost_usd=b.max_cost_usd,
            exhausted="max_rollouts"
            if exhausted == "max_rollouts"
            else "max_cost_usd"
            if exhausted == "max_cost_usd"
            else None,
        )


def delivery_status(requested: int, delivered: int) -> str:
    """``full``, ``partial`` or ``empty``."""
    if delivered == 0:
        return "empty"
    return "full" if delivered >= requested else "partial"


def check_not_unknown(names: Sequence[str]) -> None:
    """Raise :class:`NotFoundError` listing unknown task IDs (helper for reports)."""
    if names:
        raise NotFoundError(f"unknown tasks reported: {', '.join(sorted(names)[:20])}")
