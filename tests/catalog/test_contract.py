"""Contract tests every :class:`Catalog` must pass (``docs/17`` §2.2)."""

from datetime import UTC, datetime, timedelta

import pytest

from envloom.catalog import Catalog
from envloom.errors import NotFoundError
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.task import Task
from envloom.schemas.unit import Unit
from tests.fakes import MINILIB_REPO_ID, minilib_profile

RAV = "ra-000000000000"


def make_unit(i: int, *, family: str = "bugfix", status: str = "validated", repo: str = "") -> Unit:
    return Unit.model_validate(
        {
            "unit_id": f"u-{i:012x}",
            "repo_id": repo or MINILIB_REPO_ID,
            "repo_asset_version": RAV,
            "family": family,
            "family_version": "1",
            "kind": "bug",
            "source": "ast_mutation",
            "provenance": {"generator": "test", "seed_path": f"t/{i}"},
            "status": status,
            "features": {"i": i},
        }
    )


def make_task(task: str, variant: str, minutes: int = 0) -> Task:
    return Task.model_validate(
        {
            "task_id": task,
            "variant_id": variant,
            "path": f"tasks/{task}",
            "materialized_at": datetime(2026, 11, 30, tzinfo=UTC) + timedelta(minutes=minutes),
            "builder_version": "1",
            "units": ["u-000000000001"],
            "instruction_sha256": "0" * 64,
            "verifier_sha256": "0" * 64,
        }
    )


def make_rollout(rid: str, *, task: str = "t-" + "a" * 16, pv: str = "step-0") -> RolloutResult:
    return RolloutResult.model_validate(
        {
            "task_id": task,
            "policy_version": pv,
            "rollout_id": rid,
            "reward": 1.0,
            "units": [
                {"unit_id": "u-000000000001", "outcome": "solved"},
                {"unit_id": "u-000000000002", "outcome": "unsolved"},
            ],
        }
    )


def test_implements_protocol_and_migrate_is_idempotent(catalog: Catalog) -> None:
    assert isinstance(catalog, Catalog)
    catalog.migrate()


def test_repos(catalog: Catalog) -> None:
    other = minilib_profile(repo_id="r-other-11111111", name="other", status="onboarded")
    catalog.upsert_repo(other)
    catalog.upsert_repo(minilib_profile())
    assert [r.repo_id for r in catalog.list_repos()] == [MINILIB_REPO_ID, "r-other-11111111"]
    assert [r.repo_id for r in catalog.list_repos(status="onboarded")] == ["r-other-11111111"]
    assert catalog.get_repo(MINILIB_REPO_ID) == minilib_profile()
    catalog.set_repo_status("r-other-11111111", "rejected", holdout=True)
    updated = catalog.get_repo("r-other-11111111")
    assert (updated.status, updated.holdout) == ("rejected", True)
    catalog.set_repo_status("r-other-11111111", "accepted")
    assert catalog.get_repo("r-other-11111111").holdout is True
    catalog.upsert_repo(other.model_copy(update={"name": "renamed"}))
    assert catalog.get_repo("r-other-11111111").name == "renamed"
    with pytest.raises(NotFoundError):
        catalog.get_repo("r-nope-00000000")
    with pytest.raises(NotFoundError):
        catalog.set_repo_status("r-nope-00000000", "accepted")


def test_units(catalog: Catalog) -> None:
    units = [make_unit(i, family="bugfix" if i % 2 else "testwrite") for i in range(1, 7)]
    units.append(make_unit(7, status="rejected"))
    units.append(make_unit(8, repo="r-other-11111111"))
    catalog.upsert_units(list(reversed(units)))
    catalog.upsert_units([])
    assert [u.unit_id for u in catalog.list_units()] == sorted(u.unit_id for u in units)
    bugfix = catalog.list_units(repo_id=MINILIB_REPO_ID, family="bugfix", status="validated")
    assert [u.features["i"] for u in bugfix] == [1, 3, 5]
    assert len(catalog.list_units(status="rejected")) == 1
    assert len(catalog.list_units(repo_id="r-other-11111111")) == 1
    picked = catalog.get_units(["u-000000000003", "u-000000000001", "u-000000000003"])
    assert [u.unit_id for u in picked] == ["u-000000000003", "u-000000000001", "u-000000000003"]
    catalog.upsert_units([units[0].model_copy(update={"status": "blacklisted"})])
    assert catalog.get_units(["u-000000000001"])[0].status == "blacklisted"
    with pytest.raises(NotFoundError):
        catalog.get_units(["u-000000000001", "u-0000000000ff"])


def test_tasks(catalog: Catalog) -> None:
    v = "vs-" + "1" * 16
    assert catalog.find_task(v) is None
    catalog.upsert_task(make_task("t-" + "a" * 16, v))
    catalog.upsert_task(make_task("t-" + "c" * 16, "vs-" + "2" * 16))
    found = catalog.find_task(v)
    assert found is not None and found.task_id == "t-" + "a" * 16
    assert catalog.get_task("t-" + "c" * 16).variant_id == "vs-" + "2" * 16
    retired = make_task("t-" + "a" * 16, v).model_copy(update={"status": "retired"})
    catalog.upsert_task(retired)
    assert catalog.get_task("t-" + "a" * 16).status == "retired"
    with pytest.raises(NotFoundError):
        catalog.get_task("t-" + "f" * 16)


def test_rollouts_are_idempotent_and_ordered(catalog: Catalog) -> None:
    catalog.add_rollouts([make_rollout("r2"), make_rollout("r1", pv="step-1"), make_rollout("r2")])
    catalog.add_rollouts([make_rollout("r1"), make_rollout("r3", task="t-" + "b" * 16)])
    catalog.add_rollouts([])
    assert [r.rollout_id for r in catalog.list_rollouts()] == ["r2", "r1", "r3"]
    assert [r.rollout_id for r in catalog.list_rollouts(policy_version="step-1")] == ["r1"]
    assert [r.rollout_id for r in catalog.list_rollouts(task_id="t-" + "b" * 16)] == ["r3"]
    assert catalog.list_rollouts(task_id="t-" + "b" * 16, policy_version="step-1") == []
    assert catalog.list_rollouts()[1].policy_version == "step-1"  # first write wins
