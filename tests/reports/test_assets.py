import pytest

from envloom.reports import asset_pool_report, asset_pool_report_from_catalog, asset_pool_reports
from tests.fakes import MINILIB_REPO_ID, MemoryCatalog
from tests.reports.data import OTHER_REPO_ID, pool_units, unit
from tests.reports.golden import assert_golden


def test_asset_pool_counts() -> None:
    r = asset_pool_report(pool_units(), repo_id=MINILIB_REPO_ID, family="bugfix")
    assert r.units_total == 6
    assert r.by_status == {"candidate": 1, "rejected": 2, "validated": 3}
    assert r.validated == 3
    assert r.validated_rate == pytest.approx(3 / 5)
    assert r.rejection_reasons == {"leak": 1, "no_killing_test": 2}
    assert r.by_observability == {"hidden": 1, "visible": 2}
    assert r.by_operator == {"(none)": 1, "cmp_swap": 1, "drop_branch": 1}
    assert r.distinct_exclusivity_keys == 3
    assert r.naturalization_rate == pytest.approx(2 / 3)
    assert r.equivalence_failures == 1
    assert r.grounded_rate == pytest.approx(1 / 2)  # units 1 (verified) and 3 (null grounding)
    assert r.review_states == {"none": 4, "pending": 1, "rejected": 1}
    assert r.llm_calls == 3
    assert "repo_id" not in r.categorical_features
    assert r.categorical_features["missing_behavior"].counts == {"false": 2, "true": 1}
    fn_loc = r.numeric_features["fn_loc"]
    assert (fn_loc.n, fn_loc.min, fn_loc.median, fn_loc.max) == (3, 11.0, 12.0, 13.0)


def test_asset_pool_golden() -> None:
    r = asset_pool_report(pool_units(), repo_id=MINILIB_REPO_ID, family="bugfix")
    assert_golden("assets.md", r.to_markdown())


def test_input_order_does_not_matter() -> None:
    units = pool_units()
    a = asset_pool_report(units, repo_id=MINILIB_REPO_ID, family="bugfix")
    b = asset_pool_report(units[::-1], repo_id=MINILIB_REPO_ID, family="bugfix")
    assert a.to_json() == b.to_json()


def test_empty_pool_and_missing_evidence() -> None:
    r = asset_pool_report([], repo_id=MINILIB_REPO_ID, family="bugfix")
    assert r.units_total == 0
    assert r.validated_rate is None
    assert r.naturalization_rate is None
    assert r.equivalence_failures is None
    assert r.grounded_rate is None
    assert "—" in r.to_markdown()


def test_operator_falls_back_to_evidence_and_unit_id_keys() -> None:
    u = unit(1, op=None, evidence={"op": "negate_cond"}, keys=[])
    r = asset_pool_report([u], repo_id=MINILIB_REPO_ID, family="bugfix")
    assert r.by_operator == {"negate_cond": 1}
    assert r.distinct_exclusivity_keys == 1


def test_from_catalog_and_all_pools() -> None:
    catalog = MemoryCatalog()
    catalog.upsert_units(pool_units())
    r = asset_pool_report_from_catalog(catalog, MINILIB_REPO_ID, "bugfix")
    assert r.units_total == 6
    pools = [(p.repo_id, p.family) for p in asset_pool_reports(pool_units())]
    assert pools == [
        (MINILIB_REPO_ID, "bugfix"),
        (MINILIB_REPO_ID, "testwrite"),
        (OTHER_REPO_ID, "bugfix"),
    ]
