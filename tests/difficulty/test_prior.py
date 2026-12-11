"""Workspace-global prior (docs/06 §5, D-21, docs/17 E-04)."""

import numpy as np
import pytest

from envloom.difficulty import GLOBAL_PRIOR_KEY, GlobalPrior, IrtModel
from envloom.difficulty.prior import load_global_prior, save_global_prior
from envloom.errors import SchemaVersionError
from tests.difficulty._truth import make_spec, make_world
from tests.difficulty.conftest import Fitted, config
from tests.fakes import MemoryStorage


def test_export_contains_no_per_repo_or_unit_data(fitted: Fitted) -> None:
    prior = fitted.model.export_global_prior()
    storage = MemoryStorage()
    save_global_prior(storage, prior)
    assert storage.exists(GLOBAL_PRIOR_KEY)
    text = storage.read_bytes(GLOBAL_PRIOR_KEY).decode()
    for repo, units in fitted.world.units.items():
        assert repo not in text
        assert not any(u in text for u in units)
    for spec in fitted.train_specs:
        assert spec.variant_id not in text
    assert load_global_prior(storage) == prior
    fam = prior.families["bugfix"]
    assert fam.n_units == 120 and prior.n_repos == 3
    assert "size" in fam.feature_weights and "op=compare" in fam.feature_weights
    # the truth: harder with size, compare harder than arith
    assert fam.feature_weights["size"] > 0.2
    assert fam.feature_weights["op=compare"] > fam.feature_weights.get("op=arith", 0.0)
    assert fam.knobs["hint_level"].direction == "harder_down"


def test_missing_and_future_prior() -> None:
    storage = MemoryStorage()
    assert load_global_prior(storage) is None
    storage.write_bytes(GLOBAL_PRIOR_KEY, GlobalPrior(schema_version=2).model_dump_json().encode())
    with pytest.raises(SchemaVersionError):
        load_global_prior(storage)


def test_prior_makes_new_repos_warm(fitted: Fitted) -> None:
    prior = fitted.model.export_global_prior()
    new_world = make_world(500, n_repos=1, units_per_repo=40, repo_prefix="new")
    repo = sorted(new_world.units)[0]
    units = new_world.all_units()
    truth = np.array([new_world.b[u] for u in units])

    def unit_predictions(model: IrtModel) -> np.ndarray:
        model.advance("v", 0, prior_mean=fitted.model.ability("v2")[0], prior_sd=0.1)
        return np.array([model.predict(make_spec(new_world, repo, [u]), "v").p_mean for u in units])

    warm = unit_predictions(IrtModel(config(), new_world.info, global_prior=prior))
    cold = unit_predictions(IrtModel(config(), new_world.info))
    assert np.corrcoef(warm, -truth)[0, 1] > 0.6
    # without a prior every new unit has the same prior (spread is Monte Carlo noise only)
    assert float(np.std(warm)) > 5 * float(np.std(cold))
