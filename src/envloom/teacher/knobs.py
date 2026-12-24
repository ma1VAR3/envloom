"""Knob normalization and knob moves along declared directions (``docs/04`` §5, ``docs/07`` §6).

**Normalization [DEFAULT]:** the teacher always writes *every* knob of the family's knob schema,
with defaults filled in (``schema.model_validate(knobs).model_dump(mode="json")``). Two specs that
differ only in spelled-out defaults are the same variant to the teacher: archive tasks whose specs
omit defaults (e.g. from ``Workspace.sample_specs``) are matched to generated candidates through
:meth:`KnobSpace.normalize`, so they are never proposed twice under two variant IDs. Filling (rather
than omitting) defaults also gives the difficulty model the actual value of every knob, which
matters for knobs whose default is not the zero level (e.g. ``stated_count=True``).
"""

import logging
import types
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Union, get_args, get_origin

import annotated_types
from pydantic import BaseModel, ValidationError

from envloom.families.base import Family, KnobDirection
from envloom.schemas._base import KnobValue

__all__ = ["KnobMove", "KnobSpace"]

logger = logging.getLogger(__name__)

#: Integer knobs without a declared upper bound move at most this far above their default.
UNBOUNDED_INT_STEPS = 3


@dataclass(frozen=True, slots=True)
class KnobMove:
    """One step of one knob."""

    name: str
    value: KnobValue
    harder: bool
    """Whether the move makes tasks harder (per the declared direction)."""


@dataclass(frozen=True, slots=True)
class _KnobAxis:
    name: str
    kind: Literal["bool", "int", "levels"]
    direction: KnobDirection
    lo: int | None = None
    hi: int | None = None
    levels: tuple[str, ...] = ()


def _unwrap_optional(annotation: object) -> object:
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return annotation


def _int_bounds(metadata: list[object]) -> tuple[int | None, int | None]:
    lo: int | None = None
    hi: int | None = None
    for item in metadata:
        if isinstance(item, annotated_types.Ge) and isinstance(item.ge, int):
            lo = item.ge
        elif isinstance(item, annotated_types.Gt) and isinstance(item.gt, int):
            lo = item.gt + 1
        elif isinstance(item, annotated_types.Le) and isinstance(item.le, int):
            hi = item.le
        elif isinstance(item, annotated_types.Lt) and isinstance(item.lt, int):
            hi = item.lt - 1
    return lo, hi


class KnobSpace:
    """The knob schema of one family: normalization and single-step moves."""

    def __init__(self, family: Family) -> None:
        """Read the family's knob schema and declared directions."""
        self.family = family.name
        self._schema: type[BaseModel] = family.knob_schema()
        directions = dict(family.knob_directions())
        try:
            self.defaults: dict[str, KnobValue] = self._dump(self._schema())
        except ValidationError:
            logger.warning("%s: knob schema has required fields; knobs are not filled", family.name)
            self.defaults = {}
        axes: list[_KnobAxis] = []
        for name in sorted(self._schema.model_fields):
            direction = directions.get(name, "unknown")
            if direction == "unknown":
                continue  # the teacher only moves knobs whose effect on difficulty is declared
            field = self._schema.model_fields[name]
            annotation = _unwrap_optional(field.annotation)
            if annotation is bool:
                axes.append(_KnobAxis(name, "bool", direction))
            elif annotation is int:
                lo, hi = _int_bounds(list(field.metadata))
                axes.append(_KnobAxis(name, "int", direction, lo, hi))
            elif get_origin(annotation) is Literal and all(
                isinstance(a, str) for a in get_args(annotation)
            ):
                levels = tuple(str(a) for a in get_args(annotation))
                axes.append(_KnobAxis(name, "levels", direction, levels=levels))
        self._axes = tuple(axes)
        self._cache: dict[str, dict[str, KnobValue] | None] = {}

    @staticmethod
    def _dump(model: BaseModel) -> dict[str, KnobValue]:
        data = model.model_dump(mode="json")
        return {k: data[k] for k in sorted(data) if data[k] is not None}

    def normalize(self, knobs: Mapping[str, KnobValue]) -> dict[str, KnobValue] | None:
        """Knobs with every default filled in, in sorted order; ``None`` if they are invalid."""
        key = repr(sorted((k, type(v).__name__, v) for k, v in knobs.items()))
        if key in self._cache:
            cached = self._cache[key]
            return dict(cached) if cached is not None else None
        try:
            out: dict[str, KnobValue] | None = self._dump(self._schema.model_validate(dict(knobs)))
        except ValidationError:
            out = None
        if len(self._cache) > 100_000:
            self._cache.clear()
        self._cache[key] = out
        return dict(out) if out is not None else None

    def moves(self, knobs: Mapping[str, KnobValue]) -> list[KnobMove]:
        """Single-step moves of every knob with a declared direction, within its range.

        ``knobs`` must be normalized. Integers move by one within their ``ge``/``le`` bounds (at
        most :data:`UNBOUNDED_INT_STEPS` away from the default where a bound is missing), booleans
        toggle and string levels move to the adjacent ``Literal`` value.
        """
        out: list[KnobMove] = []
        for axis in self._axes:
            value = knobs.get(axis.name, self.defaults.get(axis.name))
            up_harder = axis.direction == "harder_up"
            if axis.kind == "bool" and isinstance(value, bool):
                out.append(KnobMove(axis.name, not value, harder=(not value) == up_harder))
            elif axis.kind == "int" and isinstance(value, int) and not isinstance(value, bool):
                default = self.defaults.get(axis.name, value)
                base = default if isinstance(default, int) else value
                hi = base + UNBOUNDED_INT_STEPS if axis.hi is None else axis.hi
                lo = base - UNBOUNDED_INT_STEPS if axis.lo is None else axis.lo
                if value + 1 <= hi:
                    out.append(KnobMove(axis.name, value + 1, harder=up_harder))
                if value - 1 >= lo:
                    out.append(KnobMove(axis.name, value - 1, harder=not up_harder))
            elif axis.kind == "levels" and isinstance(value, str) and value in axis.levels:
                i = axis.levels.index(value)
                if i + 1 < len(axis.levels):
                    out.append(KnobMove(axis.name, axis.levels[i + 1], harder=up_harder))
                if i > 0:
                    out.append(KnobMove(axis.name, axis.levels[i - 1], harder=not up_harder))
        return out

    def apply(self, knobs: Mapping[str, KnobValue], move: KnobMove) -> dict[str, KnobValue] | None:
        """``knobs`` with ``move`` applied, normalized (``None`` if the schema rejects it)."""
        return self.normalize({**knobs, move.name: move.value})
