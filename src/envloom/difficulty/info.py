"""What the difficulty model needs to know about units and families (``docs/06`` §2, §5).

:meth:`DifficultyModel.observe` and :meth:`DifficultyModel.predict` only receive variant specs. A
spec already names its repo and family, so the only extra knowledge the IRT model needs is:

* the **features** of each unit (inputs to the hierarchical prior on ``b_u``, ``docs/06`` §5), and
* per **family**: the composition rule of its default reward mode, the declared knob directions
  (which sign-constrain the knob effects, ``docs/04`` §5) and the order of string-valued knobs.

This module defines the minimal :class:`UnitInfo` lookup the model takes as a constructor
dependency, a static in-memory implementation, and the deterministic feature/knob encodings. The
workspace builds a :class:`UnitInfo` from the catalog and the family registry; the difficulty
package never imports a concrete family (dependency rule, AGENTS.md §5).
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

from envloom.families.base import KnobDirection
from envloom.schemas._base import KnobValue

__all__ = [
    "BIAS_FEATURE",
    "CompositionName",
    "FamilyMeta",
    "FeatureValue",
    "StaticUnitInfo",
    "UnitInfo",
    "encode_features",
    "encode_knobs",
]

#: Composition rules the IRT model implements (``docs/04`` §4, ``docs/06`` §2.2).
CompositionName = Literal["all", "fraction", "opaque"]

#: A raw unit feature value as stored on :class:`envloom.schemas.Unit`.
FeatureValue = float | int | str | bool

#: Name of the always-on intercept feature of every family's prior regression.
BIAS_FEATURE = "__bias__"


@dataclass(frozen=True, slots=True)
class FamilyMeta:
    """Family-level facts used by the difficulty model.

    Attributes:
        composition: Composition rule of the family's default reward mode.
        knob_directions: Declared difficulty direction per knob (``Family.knob_directions``).
            Knobs not listed are treated as ``unknown`` (unconstrained effect).
        knob_levels: For string-valued knobs, the ordered levels (easy to hard or as declared in
            the knob model); the level index is used as an ordinal value. String knobs without
            levels are one-hot encoded with an unconstrained effect.
    """

    composition: CompositionName = "all"
    knob_directions: Mapping[str, KnobDirection] = field(default_factory=dict)
    knob_levels: Mapping[str, Sequence[str]] = field(default_factory=dict)


@runtime_checkable
class UnitInfo(Protocol):
    """Lookup of unit features and family metadata (constructor dependency of ``IrtModel``)."""

    def unit_features(self, unit_id: str) -> Mapping[str, FeatureValue] | None:
        """Raw features of a unit (``Family.unit_features``), or ``None`` if unknown.

        Unknown units get the family intercept plus repo offset as prior mean.
        """
        ...

    def family_meta(self, family: str) -> FamilyMeta | None:
        """Metadata of a family, or ``None`` for the default (``all``, no declared knobs)."""
        ...


class StaticUnitInfo:
    """In-memory :class:`UnitInfo` built from plain mappings (tests, replay, simple embedders)."""

    def __init__(
        self,
        features: Mapping[str, Mapping[str, FeatureValue]] | None = None,
        families: Mapping[str, FamilyMeta] | None = None,
    ) -> None:
        """Create the lookup.

        Args:
            features: Raw features keyed by unit ID.
            families: Family metadata keyed by family name.
        """
        self._features = dict(features or {})
        self._families = dict(families or {})

    def unit_features(self, unit_id: str) -> Mapping[str, FeatureValue] | None:
        """Return the stored features of ``unit_id``."""
        return self._features.get(unit_id)

    def family_meta(self, family: str) -> FamilyMeta | None:
        """Return the stored metadata of ``family``."""
        return self._families.get(family)


def _squash(value: float) -> float:
    # Signed log keeps counts and sizes (e.g. function length 3..400) on a scale where a weak
    # N(0, 1) prior on the weight is sensible, without needing pool-wide standardization
    # (which would make the encoding depend on which other units exist).
    return math.copysign(math.log1p(abs(value)), value)


def encode_features(raw: Mapping[str, FeatureValue] | None) -> dict[str, float]:
    """Encode raw unit features as named numeric values [DEFAULT].

    ``bool`` → 0/1; numbers → ``sign(x)*log(1 + |x|)``; strings → one-hot ``"name=value"``.
    Non-finite numbers are dropped. The intercept :data:`BIAS_FEATURE` is always present.
    The encoding of a unit depends only on its own features (determinism, ``docs/09``).
    """
    out: dict[str, float] = {BIAS_FEATURE: 1.0}
    for name in sorted(raw or {}):
        value = (raw or {})[name]
        if isinstance(value, bool):
            out[name] = 1.0 if value else 0.0
        elif isinstance(value, int | float):
            if math.isfinite(float(value)):
                out[name] = _squash(float(value))
        else:
            out[f"{name}={value}"] = 1.0
    return out


def encode_knobs(
    knobs: Mapping[str, KnobValue], meta: FamilyMeta
) -> dict[str, tuple[float, KnobDirection]]:
    """Encode knob values as named numeric features with their difficulty direction.

    ``bool`` → 0/1, numbers as-is, strings with declared levels → level index; other strings →
    one-hot ``"name=value"`` with direction ``unknown`` (their sign cannot be declared).

    Returns:
        ``{feature_name: (value, direction)}`` in sorted name order.
    """
    out: dict[str, tuple[float, KnobDirection]] = {}
    for name in sorted(knobs):
        value = knobs[name]
        direction: KnobDirection = meta.knob_directions.get(name, "unknown")
        if isinstance(value, bool):
            out[name] = (1.0 if value else 0.0, direction)
        elif isinstance(value, int | float):
            out[name] = (float(value), direction)
        else:
            levels = list(meta.knob_levels.get(name, ()))
            if value in levels:
                out[name] = (float(levels.index(value)), direction)
            else:
                out[f"{name}={value}"] = (1.0, "unknown")
    return out
