"""Tests for persisted schemas (docs/02 §4)."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from envloom.schemas import EVENT_ADAPTER, RolloutResult, VariantSpec, VerifierOutput
from envloom.schemas.events import ProposalEvent, RolloutEvent
from envloom.schemas.packet import DifficultyEstimate
from envloom.schemas.rollout import RolloutUnit

TASK_ID = "t-0123456789abcdef"
RAV = "ra-0123456789ab"


def _spec(units: list[str], **knobs: int | bool) -> VariantSpec:
    return VariantSpec.create(
        repo_id="r-demo-01234567",
        repo_asset_version=RAV,
        family="bugfix",
        family_version="1",
        unit_ids=units,
        knobs=knobs,
    )


def test_variant_spec_create_sorts_and_hashes() -> None:
    a = _spec(["u-bbbbbbbbbbbb", "u-aaaaaaaaaaaa"], hint_level=1)
    b = _spec(["u-aaaaaaaaaaaa", "u-bbbbbbbbbbbb"], hint_level=1)
    assert a == b
    assert a.unit_ids == ("u-aaaaaaaaaaaa", "u-bbbbbbbbbbbb")
    assert a.variant_id != _spec(["u-aaaaaaaaaaaa"], hint_level=1).variant_id


def test_variant_spec_rejects_tampered_id_or_unsorted_units() -> None:
    good = _spec(["u-aaaaaaaaaaaa"])
    data = good.model_dump()
    data["knobs"] = {"hint_level": 3}
    with pytest.raises(ValidationError, match="does not match content"):
        VariantSpec.model_validate(data)
    data = good.model_dump()
    data["unit_ids"] = ["u-bbbbbbbbbbbb", "u-aaaaaaaaaaaa"]
    with pytest.raises(ValidationError, match="sorted and unique"):
        VariantSpec.model_validate(data)


def test_variant_spec_roundtrips_through_json() -> None:
    spec = _spec(["u-aaaaaaaaaaaa"], stated_count=True)
    assert VariantSpec.model_validate_json(spec.model_dump_json()) == spec


def test_records_are_frozen_and_reject_unknown_fields() -> None:
    spec = _spec(["u-aaaaaaaaaaaa"])
    with pytest.raises(ValidationError):
        spec.family = "other"  # type: ignore[misc]  # asserting immutability at runtime
    with pytest.raises(ValidationError, match="Extra inputs"):
        VerifierOutput.model_validate(
            {"reward_mode": "binary", "reward": 1.0, "units": [], "surprise": 1}
        )


def test_rollout_result_infra_rules() -> None:
    ok = RolloutResult(task_id=TASK_ID, policy_version="step-0", rollout_id="r1", reward=1.0)
    assert ok.usable_for_learning
    bad = RolloutResult(
        task_id=TASK_ID,
        policy_version="step-0",
        rollout_id="r2",
        infra_error=True,
        infra_error_kind="verifier_timeout",
    )
    assert not bad.usable_for_learning
    with pytest.raises(ValidationError):
        RolloutResult(
            task_id=TASK_ID, policy_version="p", rollout_id="r3", infra_error_kind="timeout"
        )


def test_event_log_lines_parse_by_type() -> None:
    result = RolloutResult(
        task_id=TASK_ID,
        policy_version="step-0",
        rollout_id="r1",
        units=[RolloutUnit(unit_id="u-aaaaaaaaaaaa", outcome="solved")],
    )
    ev = RolloutEvent(seq=3, ts=datetime(2026, 11, 30, tzinfo=UTC), payload=result)
    parsed = EVENT_ADAPTER.validate_json(ev.model_dump_json())
    assert isinstance(parsed, RolloutEvent)
    assert parsed.payload.units[0].outcome == "solved"

    proposal_line = (
        '{"seq":4,"ts":"2026-11-30T00:00:00Z","type":"proposal","payload":'
        '{"request_id":"q1","n":1,"policy_version":"step-0","candidates":[],'
        '"selected":[],"rng_path":"teacher/s-1/proposal/4"}}'
    )
    assert isinstance(EVENT_ADAPTER.validate_json(proposal_line), ProposalEvent)
    with pytest.raises(ValidationError):
        EVENT_ADAPTER.validate_json('{"seq":1,"ts":"2026-11-30T00:00:00Z","type":"bogus"}')


def test_difficulty_estimate_interval() -> None:
    DifficultyEstimate(p_mean=0.5, p_ci90=(0.3, 0.7), n_obs=8)
    with pytest.raises(ValidationError):
        DifficultyEstimate(p_mean=0.9, p_ci90=(0.3, 0.7), n_obs=8)
