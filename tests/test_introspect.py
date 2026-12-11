"""Machine-readable descriptions derived from the pydantic models (E-15)."""

import json
from typing import get_args

from pydantic import BaseModel, Field
from typer.testing import CliRunner

from envloom.cli import app
from envloom.config.models import GOAL_HELP, EnvloomConfig, Goal
from envloom.families.registry import list_families
from envloom.introspect import attribute_docs, describe, describe_model


class _Inner(BaseModel):
    """Inner section."""

    depth: int = Field(default=3, ge=1, le=10)
    """How deep."""


class _Demo(BaseModel):
    # A comment above a field becomes its help.
    mode: str = "a"
    ratio: float = Field(default=0.5, gt=0.0, lt=1.0, description="Explicit description wins.")
    inner: _Inner = Field(default_factory=_Inner)
    maybe: int | None = None


def test_describe_model_derives_everything() -> None:
    assert attribute_docs(_Demo)["mode"] == "A comment above a field becomes its help."
    fields = {f.key: f for f in describe_model(_Demo)}
    assert fields["mode"].help == "A comment above a field becomes its help."
    assert fields["ratio"].help == "Explicit description wins."
    assert fields["ratio"].exclusive_minimum == 0.0 and fields["ratio"].exclusive_maximum == 1.0
    assert fields["inner"].kind == "section" and fields["inner"].help == "Inner section."
    depth = fields["inner.depth"]
    assert (depth.minimum, depth.maximum, depth.default, depth.help) == (1.0, 10.0, 3, "How deep.")
    assert fields["maybe"].nullable and fields["maybe"].type == "integer"
    assert fields["maybe"].default is None and fields["maybe"].has_default


def test_describe_defaults() -> None:
    desc = describe()
    assert [g.name for g in desc.goals] == list(get_args(Goal)) == list(GOAL_HELP)
    assert [g.name for g in desc.goals if g.default] == ["general"]
    assert sorted(f.name for f in desc.families) == sorted(list_families())
    config = {f.key: f for f in desc.config}
    assert "families" not in config
    band = config["teacher.band"]
    assert band.default == [0.25, 0.75] and band.json_schema["type"] == "array"
    assert config["goal"].choices == list(get_args(Goal)) and config["goal"].help
    assert config["runner.harness"].choices == ["builtin", "harbor"]
    assert config["runner.max_concurrency"].minimum == 1.0
    assert config["calibration.rollouts_per_task"].help
    bugfix = next(f for f in desc.families if f.name == "bugfix")
    knobs = {k.key: k for k in bugfix.knobs}
    assert knobs["hint_level"].allowed == [0, 1, 2, 3]
    assert set(bugfix.knob_directions) == set(knobs)
    assert any(c.key == "families.bugfix.assets.max_functions" for c in bugfix.config)
    # Every value is JSON.
    json.dumps(desc.model_dump(mode="json"))


def test_describe_with_workspace_values() -> None:
    cfg = EnvloomConfig.model_validate(
        {"goal": "test_writing", "teacher": {"group_size": 4}, "families": {"bugfix": {}}}
    )
    desc = describe(cfg, families=["bugfix"])
    config = {f.key: f for f in desc.config}
    assert config["teacher.group_size"].value == 4 and config["teacher.group_size"].default == 8
    assert [g.name for g in desc.goals if g.default] == ["test_writing"]
    assert [f.name for f in desc.families] == ["bugfix"]


def test_describe_cli() -> None:
    cli = CliRunner()
    out = cli.invoke(app, ["describe", "goals"])
    assert out.exit_code == 0 and {g["name"] for g in json.loads(out.output)} == set(GOAL_HELP)
    out = cli.invoke(app, ["describe", "knobs", "--family", "bugfix"])
    assert out.exit_code == 0 and "hint_level" in {
        k["key"] for k in json.loads(out.output)["bugfix"]
    }
    out = cli.invoke(app, ["describe", "--schema"])
    assert out.exit_code == 0 and "FieldDescription" in out.output
    assert cli.invoke(app, ["describe", "nonsense"]).exit_code == 2
