"""Phase 0 interface stubs: protocols are implementable and the facade fails loudly until built."""

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest
from pydantic import JsonValue
from typer.testing import CliRunner

from envloom.cli import app
from envloom.difficulty import DifficultyModel, FitReport, PosteriorSample, Prediction
from envloom.schemas import RolloutResult, VariantSpec
from envloom.session import TaskHandle, TaskSource
from envloom.workspace import Workspace


class _ConstSample:
    def pass_probability(self, spec: VariantSpec, policy_version: str) -> float:
        return 0.5


class _ConstModel:
    """Trivial model predicting 0.5 everywhere; proves the protocol is implementable."""

    def observe(self, results: Sequence[RolloutResult], specs: Mapping[str, VariantSpec]) -> None:
        return None

    def advance(self, policy_version: str, train_steps: int, parent: str | None = None) -> None:
        return None

    def refit(self) -> FitReport:
        return FitReport(kind="refit", n_observations=0)

    def predict(self, spec: VariantSpec, policy_version: str | None = None) -> Prediction:
        return Prediction(p_mean=0.5, p_ci90=(0.1, 0.9), reward_mean=0.5, reward_var=0.25, n_obs=0)

    def sample(self, rng: np.random.Generator) -> PosteriorSample:
        return _ConstSample()

    def state_dict(self) -> dict[str, JsonValue]:
        return {}

    def load_state_dict(self, state: Mapping[str, JsonValue]) -> None:
        return None


class _ListSource:
    def __init__(self, handles: list[TaskHandle]) -> None:
        self._handles = handles

    def next_batch(self, n: int) -> list[TaskHandle]:
        return self._handles[:n]

    def __iter__(self) -> Iterator[TaskHandle]:
        return iter(self._handles)


def test_protocols_are_implementable() -> None:
    model = _ConstModel()
    assert isinstance(model, DifficultyModel)
    assert isinstance(model.sample(np.random.default_rng(0)), PosteriorSample)
    handle = TaskHandle(task_id="t-0123456789abcdef", path=Path("tasks/x"), group_size=8)
    source = _ListSource([handle])
    assert isinstance(source, TaskSource)
    assert source.next_batch(4) == [handle]


def test_workspace_methods_are_explicit_stubs(tmp_path: Path) -> None:
    cfg = {"resources": {"local_cache_dir": str(tmp_path / "cache")}}
    with Workspace.init(tmp_path / "ws", config=cfg) as ws:
        with pytest.raises(NotImplementedError, match="Phase 3"):
            ws.session("s", policy_version="step-0")
        with pytest.raises(NotImplementedError, match="integration"):
            ws.onboard(["x"])


def test_cli_schemas_export(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["schemas", "export", str(tmp_path)])
    assert result.exit_code == 0
    assert (tmp_path / "variant_spec.schema.json").is_file()
    assert (tmp_path / "event.schema.json").is_file()
