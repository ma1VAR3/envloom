"""Workspace-global difficulty prior (``docs/06`` §5, D-21, ``docs/17`` E-04).

The prior holds what transfers across sessions and repos of one workspace: per-family feature
weights of the unit-difficulty regression, knob/load/regression parameters, and the
*distribution* of repo offsets (mean and standard deviation). It holds no per-repo and no
per-unit data, so it can never leak one repo's or unit's estimates into another workspace
(E-04). It is stored as ``difficulty/global_prior.json`` in the workspace's :class:`Storage` and
is only read or written through the functions below; nothing crosses workspaces implicitly.
"""

from pydantic import Field

from envloom.errors import SchemaVersionError
from envloom.ids import canonical_json
from envloom.schemas._base import Record, VersionedRecord
from envloom.storage.base import Storage

__all__ = [
    "GLOBAL_PRIOR_KEY",
    "FamilyPrior",
    "GlobalPrior",
    "KnobPrior",
    "load_global_prior",
    "save_global_prior",
]

#: Storage key of the workspace-global prior.
GLOBAL_PRIOR_KEY = "difficulty/global_prior.json"


class KnobPrior(Record):
    """Fitted raw effect of one knob feature (before the sign/softplus transform)."""

    raw: float
    direction: str
    regression: float = 0.0
    """Effect of the knob on the regression sub-model's logit."""


class FamilyPrior(Record):
    """Fitted family-level parameters."""

    feature_weights: dict[str, float] = Field(default_factory=dict)
    """Weights ``w_f`` of encoded unit features (including the intercept ``__bias__``)."""
    knobs: dict[str, KnobPrior] = Field(default_factory=dict)
    load_raw: float = -1.0
    """``lambda_f = softplus(load_raw)``."""
    regression_intercept: float = 4.0
    regression_ability_raw: float = -2.0
    regression_load_raw: float = -2.0
    n_units: int = Field(default=0, ge=0)
    """Number of units the weights were fitted on (aggregate count only)."""


class GlobalPrior(VersionedRecord):
    """Serialized workspace-global prior (``difficulty/global_prior.json``)."""

    model: str = "irt_v1"
    families: dict[str, FamilyPrior] = Field(default_factory=dict)
    repo_offset_mean: float = 0.0
    repo_offset_sd: float = Field(default=0.7, gt=0)
    n_repos: int = Field(default=0, ge=0)
    """Number of repos the offset distribution was fitted on (aggregate count only)."""


def save_global_prior(storage: Storage, prior: GlobalPrior) -> None:
    """Write ``prior`` as canonical JSON to :data:`GLOBAL_PRIOR_KEY` (overwrites)."""
    storage.write_bytes(GLOBAL_PRIOR_KEY, canonical_json(prior.model_dump(mode="json")))


def load_global_prior(storage: Storage) -> GlobalPrior | None:
    """Read the workspace-global prior, or ``None`` if the workspace has none yet.

    Raises:
        envloom.errors.SchemaVersionError: If the file was written by a newer schema version.
    """
    if not storage.exists(GLOBAL_PRIOR_KEY):
        return None
    prior = GlobalPrior.model_validate_json(storage.read_bytes(GLOBAL_PRIOR_KEY))
    if prior.schema_version > 1:
        raise SchemaVersionError(
            f"{GLOBAL_PRIOR_KEY} has schema_version {prior.schema_version}; upgrade envloom"
        )
    return prior
