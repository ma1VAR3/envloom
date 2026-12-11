"""Difficulty-model wiring for a workspace (``docs/06`` §5, §8; D-21).

The IRT model only sees variant specs, so it takes a :class:`~envloom.difficulty.UnitInfo` lookup.
This module builds one from a workspace without importing any concrete family: unit records come
from the catalog, features from ``Family.unit_features`` and family metadata from the plugin's
composition rule, ``knob_directions()`` and knob schema, all through the family registry
(dependency rule, AGENTS.md §5).

Composition rules map onto the three rules ``irt_v1`` implements [DEFAULT]:

* ``all``, ``fraction`` and ``opaque`` map to themselves;
* thresholded rules (``threshold_fraction``, e.g. testwrite's binary reward "at least
  ``ceil(t*n)`` units", and ``k_of_n``) map to ``fraction``. Unit-level learning is exact (the
  model learns from per-unit outcomes either way); only the task-level summary is approximate:
  ``reward_mean``/``reward_var`` describe the solved fraction, and ``p_mean`` stays the
  probability that every unit is solved;
* any other (custom) rule maps to ``opaque`` with a warning: the task is learned as one item and
  predicted through the Beta fallback blend (``docs/06`` §7). Pass ``compositions=`` to choose
  explicitly.

String-valued knobs are ordinal in the order of the values of their ``Literal`` annotation in the
family's knob schema; the declared direction refers to that order (``docs/04`` §5).
"""

import logging
import types
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Literal, Union, get_args, get_origin

from pydantic import BaseModel

from envloom.difficulty.base import FitReport
from envloom.difficulty.info import CompositionName, FamilyMeta, FeatureValue
from envloom.errors import FamilyNotFoundError, NotFoundError
from envloom.events.bus import new_event
from envloom.families.base import Family
from envloom.families.registry import get_family
from envloom.schemas._base import RewardMode
from envloom.schemas.events import ModelUpdatedEvent, ModelUpdatedPayload
from envloom.schemas.unit import Unit

if TYPE_CHECKING:
    from envloom.workspace.core import Workspace

__all__ = [
    "COMPOSITION_MAP",
    "WorkspaceUnitInfo",
    "family_meta",
    "knob_levels",
    "model_updated_publisher",
]

_log = logging.getLogger(__name__)

#: Composition rule name (``CompositionRule.name``) -> rule implemented by ``irt_v1`` [DEFAULT].
COMPOSITION_MAP: Mapping[str, CompositionName] = {
    "all": "all",
    "fraction": "fraction",
    "opaque": "opaque",
    "threshold_fraction": "fraction",
    "k_of_n": "fraction",
}


def _literal_strings(annotation: object) -> list[str] | None:
    origin = get_origin(annotation)
    if origin is Literal:
        args = get_args(annotation)
        return list(args) if all(isinstance(a, str) for a in args) else None
    if origin is Union or origin is types.UnionType:
        for arg in get_args(annotation):
            found = _literal_strings(arg)
            if found is not None:
                return found
    return None


def knob_levels(schema: type[BaseModel]) -> dict[str, list[str]]:
    """Ordered levels of every string-valued knob, from the ``Literal`` annotations of ``schema``.

    ``X | None`` is unwrapped; knobs of other types are left out (they are encoded numerically).
    """
    out: dict[str, list[str]] = {}
    for name in sorted(schema.model_fields):
        levels = _literal_strings(schema.model_fields[name].annotation)
        if levels:
            out[name] = levels
    return out


def family_meta(
    family: Family,
    reward_mode: RewardMode | None = None,
    *,
    composition: CompositionName | None = None,
) -> FamilyMeta:
    """:class:`FamilyMeta` of a family plugin for one reward mode.

    Args:
        family: The family plugin.
        reward_mode: Reward mode whose composition rule applies; the plugin's first (default)
            reward mode if ``None``.
        composition: Explicit rule, bypassing :data:`COMPOSITION_MAP`.
    """
    if composition is None:
        mode = reward_mode if reward_mode is not None else family.reward_modes()[0]
        rule = family.composition(mode).name
        mapped = COMPOSITION_MAP.get(rule)
        if mapped is None:
            _log.warning(
                "family %r: composition rule %r is not supported by the difficulty model; "
                "treating its tasks as opaque (Beta fallback)",
                family.name,
                rule,
            )
            mapped = "opaque"
        composition = mapped
    return FamilyMeta(
        composition=composition,
        knob_directions=dict(family.knob_directions()),
        knob_levels=knob_levels(family.knob_schema()),
    )


class WorkspaceUnitInfo:
    """:class:`~envloom.difficulty.UnitInfo` backed by a workspace's catalog and family registry.

    Unit features are loaded lazily (or in bulk with :meth:`preload`) and cached; unknown units
    return ``None`` (the model then uses the family intercept and repo offset). Not thread-safe,
    like the model that uses it.

    Args:
        ws: The workspace.
        reward_modes: Reward mode per family (default: each plugin's default mode).
        compositions: Explicit composition rule per family (overrides the mapping).
    """

    def __init__(
        self,
        ws: "Workspace",
        *,
        reward_modes: Mapping[str, RewardMode] | None = None,
        compositions: Mapping[str, CompositionName] | None = None,
    ) -> None:
        self._catalog = ws.catalog
        self._reward_modes = dict(reward_modes or {})
        self._compositions = dict(compositions or {})
        self._features: dict[str, dict[str, FeatureValue]] = {}
        self._meta: dict[str, FamilyMeta | None] = {}

    def _encode(self, unit: Unit) -> dict[str, FeatureValue]:
        try:
            plugin = get_family(unit.family)
        except FamilyNotFoundError:
            return dict(unit.features)
        return dict(plugin.unit_features(unit))

    def preload(self, *, repo_id: str | None = None, family: str | None = None) -> int:
        """Cache the features of all validated units matching the filters; returns the count."""
        units = self._catalog.list_units(repo_id=repo_id, family=family, status="validated")
        for unit in units:
            self._features[unit.unit_id] = self._encode(unit)
        return len(units)

    def unit_features(self, unit_id: str) -> Mapping[str, FeatureValue] | None:
        """Features of ``unit_id`` via ``Family.unit_features`` (``None`` if not in the catalog)."""
        cached = self._features.get(unit_id)
        if cached is not None:
            return cached
        try:
            (unit,) = self._catalog.get_units([unit_id])
        except NotFoundError:
            return None
        feats = self._encode(unit)
        self._features[unit_id] = feats
        return feats

    def family_meta(self, family: str) -> FamilyMeta | None:
        """Metadata of a registered family (``None`` for unknown families: model defaults)."""
        if family not in self._meta:
            try:
                plugin = get_family(family)
            except FamilyNotFoundError:
                self._meta[family] = None
            else:
                self._meta[family] = family_meta(
                    plugin,
                    self._reward_modes.get(family),
                    composition=self._compositions.get(family),
                )
        return self._meta[family]


def model_updated_publisher(ws: "Workspace") -> Callable[[FitReport], None]:
    """A callback for ``IrtModel(on_report=...)`` that publishes ``model_updated`` events.

    The payload's metrics are the report's metrics plus ``n_observations`` and ``duration_s``.
    """

    def publish(report: FitReport) -> None:
        kind: Literal["online", "refit"] = "online" if report.kind == "online" else "refit"
        metrics = {
            **report.metrics,
            "n_observations": float(report.n_observations),
            "duration_s": report.duration_s,
        }
        ws.events.publish(
            new_event(
                ModelUpdatedEvent,
                ModelUpdatedPayload(kind=kind, metrics=dict(sorted(metrics.items()))),
            )
        )

    return publish
