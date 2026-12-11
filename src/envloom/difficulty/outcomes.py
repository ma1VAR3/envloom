"""Task-level outcomes derived from rollout results (shared by the model, baselines and replay)."""

from envloom.difficulty.info import CompositionName
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.variant import VariantSpec

__all__ = ["pass_outcome"]


def pass_outcome(
    result: RolloutResult, spec: VariantSpec, composition: CompositionName
) -> float | None:
    """Whether a rollout fully succeeded: the event that ``Prediction.p_mean`` predicts.

    * ``all``: every unit of the spec solved and no regressions;
    * ``fraction``: every unit solved (fraction rewards carry no regression term by default);
    * ``opaque`` (or no per-unit results): the reward clipped to ``[0, 1]``.

    Returns ``None`` when the outcome is unknown (an ``error`` unit outcome, or no reward for an
    opaque task).
    """
    if composition == "opaque" or not result.units:
        if result.reward is None:
            return None
        return min(max(float(result.reward), 0.0), 1.0)
    outcomes = {u.unit_id: u.outcome for u in result.units}
    if any(outcomes.get(u) == "error" for u in spec.unit_ids):
        return None
    solved = all(outcomes.get(u) == "solved" for u in spec.unit_ids)
    if composition == "all":
        solved = solved and result.regressions == 0
    return 1.0 if solved else 0.0
