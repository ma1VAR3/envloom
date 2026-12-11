"""Knob normalization and moves (docs/04 §5)."""

from typing import Literal

from pydantic import BaseModel, Field

from envloom.families.base import KnobDirection
from envloom.sim import SyntheticFamily
from envloom.teacher import KnobSpace
from envloom.teacher.bandit import KNOB_DRIVEN_KINDS
from envloom.workspace.ops import KNOB_DRIVEN_KINDS as WORKSPACE_KNOB_DRIVEN_KINDS


class _Knobs(BaseModel):
    level: Literal["easy", "medium", "hard"] = "medium"
    count: int = Field(default=0, ge=0)
    free: int = 2
    flag: bool | None = None
    ratio: float = 0.5


class _Family(SyntheticFamily):
    name = "custom"

    def knob_schema(self) -> type[BaseModel]:
        return _Knobs

    def knob_directions(self) -> dict[str, KnobDirection]:
        return {
            "level": "harder_up",
            "count": "harder_down",
            "free": "harder_up",
            "ratio": "harder_up",
        }


def test_normalize_fills_defaults_and_rejects_invalid() -> None:
    space = KnobSpace(SyntheticFamily())
    assert space.normalize({}) == {"decoys": 0, "hint_level": 0, "stated_count": True}
    assert space.normalize({"hint_level": 2}) == {
        "decoys": 0,
        "hint_level": 2,
        "stated_count": True,
    }
    assert space.normalize({"hint_level": 9}) is None
    assert space.normalize({"nope": 1}) is None


def test_moves_follow_declared_directions_and_bounds() -> None:
    space = KnobSpace(SyntheticFamily())
    moves = {(m.name, m.value): m.harder for m in space.moves(space.normalize({}) or {})}
    # hint_level 0 (harder_down): only up, which is easier; decoys 0 (harder_up): only up, harder;
    # stated_count True (harder_down): toggling to False is harder.
    assert moves == {("decoys", 1): True, ("hint_level", 1): False, ("stated_count", False): True}
    top = space.normalize({"hint_level": 2, "decoys": 3}) or {}
    names = {(m.name, m.value) for m in space.moves(top)}
    assert ("hint_level", 3) not in names and ("decoys", 4) not in names
    assert ("hint_level", 1) in names and ("decoys", 2) in names


def test_literal_levels_and_unbounded_ints() -> None:
    space = KnobSpace(_Family())
    knobs = space.normalize({}) or {}
    assert knobs == {"count": 0, "free": 2, "level": "medium", "ratio": 0.5}  # None dropped
    moves = {(m.name, m.value): m.harder for m in space.moves(knobs)}
    assert moves[("level", "hard")] is True and moves[("level", "easy")] is False
    assert moves[("count", 1)] is False and ("count", -1) not in moves
    assert moves[("free", 3)] is True and moves[("free", 1)] is False
    assert not any(name == "ratio" for name, _ in moves)  # floats are not moved
    far = space.normalize({"free": 5}) or {}
    assert ("free", 6) not in {(m.name, m.value) for m in space.moves(far)}


def test_knob_driven_kinds_match_workspace() -> None:
    assert KNOB_DRIVEN_KINDS == WORKSPACE_KNOB_DRIVEN_KINDS
