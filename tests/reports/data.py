"""Small, hand-built report inputs shared by the report tests (deterministic, no I/O)."""

from datetime import UTC, datetime

from pydantic import JsonValue

from envloom.schemas.repo import FeasibilityCheck, RepoProfile
from envloom.schemas.task import GateResult, Task
from envloom.schemas.unit import Locus, Provenance, ReviewInfo, Unit, UnitStatus
from tests.fakes import MINILIB_REPO_ID, minilib_profile

RAV = "ra-" + "a" * 12
OTHER_REPO_ID = "r-otherlib-11111111"
GOLDEN_TIME = datetime(2026, 11, 30, tzinfo=UTC)


def profile_with_checks() -> RepoProfile:
    """minilib with a realistic feasibility table (one failing soft and hard check) and flakes."""
    p = minilib_profile()
    return p.model_copy(
        update={
            "feasibility": p.feasibility.model_copy(
                update={
                    "score": 0.62,
                    "recommendation": "review",
                    "checks": [
                        FeasibilityCheck(
                            name="license_permissive", passed=True, value="MIT", threshold=True
                        ),
                        FeasibilityCheck(
                            name="min_tests", passed=False, value=41, threshold=300, note="small"
                        ),
                        FeasibilityCheck(
                            name="loc_range",
                            passed=False,
                            value=120,
                            threshold="2000-60000",
                            hard=False,
                        ),
                        FeasibilityCheck(
                            name="min_api_doc_coverage", passed=True, value=0.9, threshold=0.4
                        ),
                    ],
                }
            ),
            "tests": p.tests.model_copy(
                update={"flaky": ["tests/test_b.py::test_y", "tests/test_a.py::test_x|odd"]}
            ),
            "timings": {"inventory": 1.5, "fetch": 0.25},
        }
    )


def other_profile() -> RepoProfile:
    """A second, rejected, held-out repository."""
    p = minilib_profile()
    return p.model_copy(
        update={
            "repo_id": OTHER_REPO_ID,
            "name": "otherlib",
            "status": "rejected",
            "holdout": True,
            "feasibility": p.feasibility.model_copy(
                update={
                    "score": 0.1,
                    "recommendation": "reject",
                    "checks": [FeasibilityCheck(name="installs_offline", passed=False)],
                }
            ),
        }
    )


def unit(
    n: int,
    *,
    status: UnitStatus = "validated",
    repo_id: str = MINILIB_REPO_ID,
    family: str = "bugfix",
    observability: str = "visible",
    op: str | None = "cmp_swap",
    evidence: dict[str, JsonValue] | None = None,
    reasons: list[str] | None = None,
    keys: list[str] | None = None,
    review: str = "none",
    llm_calls: int = 0,
) -> Unit:
    """A bugfix-like unit; ``n`` makes the ID and locus unique."""
    features: dict[str, float | int | str | bool] = {
        "fn_loc": 10 + n,
        "missing_behavior": n % 2 == 0,
        "repo_id": repo_id,
    }
    if op is not None:
        features["op"] = op
    return Unit.model_validate(
        {
            "unit_id": f"u-{n:012x}",
            "repo_id": repo_id,
            "repo_asset_version": RAV,
            "family": family,
            "family_version": "1",
            "kind": "bug",
            "locus": Locus(file="minilib/a.py", qualname=f"f{n}", line_start=1, line_end=2),
            "exclusivity_keys": keys if keys is not None else [f"minilib.a.f{n % 3}"],
            "observability": observability,
            "evidence": evidence or {},
            "features": features,
            "source": "ast_mutation",
            "provenance": Provenance(
                generator="test", seed_path="x", llm_calls=[f"k{i}" for i in range(llm_calls)]
            ),
            "status": status,
            "rejection_reasons": reasons or [],
            "review": ReviewInfo(state=review),
        }
    )


def pool_units() -> list[Unit]:
    """Six minilib bugfix units with mixed statuses/evidence, plus noise from other pools."""
    return [
        unit(
            1,
            evidence={
                "naturalized": True,
                "equivalence": {"passed": True},
                "grounding": {"verified": True},
            },
            observability="hidden",
            llm_calls=3,
        ),
        unit(2, evidence={"naturalized": False, "equivalence": {"passed": True}}, op=None),
        unit(3, evidence={"naturalized": True, "grounding": None}, op="drop_branch"),
        unit(4, status="rejected", reasons=["no_killing_test", "leak"], review="rejected"),
        unit(
            5,
            status="rejected",
            reasons=["no_killing_test"],
            evidence={"equivalence": {"passed": False}},
        ),
        unit(6, status="candidate", review="pending"),
        unit(7, repo_id=OTHER_REPO_ID),
        unit(8, family="testwrite"),
    ]


def task(
    n: int, *, status: str = "valid", gates: dict[str, bool] | None = None, units: int = 1
) -> Task:
    """A task record with the given gate outcomes (duration = gate index + 1 seconds)."""
    gates = gates if gates is not None else {"nop": True, "oracle": True}
    return Task.model_validate(
        {
            "task_id": f"t-{n:016x}",
            "variant_id": f"vs-{n:016x}",
            "path": f"tasks/t-{n:016x}",
            "materialized_at": "2026-11-30T00:00:00Z",
            "builder_version": "0",
            "gates": [
                GateResult(name=name, passed=ok, duration_s=float(i + 1))
                for i, (name, ok) in enumerate(sorted(gates.items()))
            ],
            "status": status,
            "units": [f"u-{n * 100 + i:012x}" for i in range(units)],
            "instruction_sha256": "0" * 64,
            "verifier_sha256": "0" * 64,
        }
    )


def tasks() -> list[Task]:
    """Four tasks: three valid, one invalid failing oracle and leak_scan."""
    return [
        task(3, units=3, gates={"nop": True, "oracle": True, "leak_scan": True}),
        task(1),
        task(2, units=3),
        task(
            4, status="invalid", units=6, gates={"nop": True, "oracle": False, "leak_scan": False}
        ),
    ]
