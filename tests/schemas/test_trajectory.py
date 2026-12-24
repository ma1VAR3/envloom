"""The trajectory format and its storage-key convention (E-11)."""

import pytest

from envloom.schemas import json_schemas
from envloom.schemas.trajectory import Trajectory, is_trajectory_key, trajectory_key


def test_trajectory_key_shape() -> None:
    key = trajectory_key("s-01JABCDEF", "t-0123456789abcdef-0")
    assert key == "trajectories/s-01JABCDEF/t-0123456789abcdef-0.json"
    assert is_trajectory_key(key)
    assert not is_trajectory_key("s3://bucket/elsewhere/r1.json")
    assert not is_trajectory_key("trajectories/a/b/c.json")
    for owner, rollout in [("a/b", "r"), ("..", "r"), ("s", ""), ("s", "../x"), (".s", "r")]:
        with pytest.raises(ValueError):
            trajectory_key(owner, rollout)


def test_trajectory_round_trip_and_schema() -> None:
    traj = Trajectory(
        rollout_id="r1",
        owner_id="c-1",
        task_id="t-0123456789abcdef",
        policy_version="v0",
        harness="envloom-bash/1",
        exit_reason="submitted",
        messages=[{"role": "system", "content": "hi"}],
    )
    assert Trajectory.model_validate_json(traj.model_dump_json()) == traj
    schema = json_schemas()["trajectory"]
    assert "logprobs" not in str(schema) and "token_ids" not in str(schema)
