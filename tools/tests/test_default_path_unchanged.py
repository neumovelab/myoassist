"""Without extension hooks, observations and rewards are the ones from before the hooks existed.

`data/default_path_returns.json` was recorded at the last commit without them. The same seeds and the same
actions have to give the same numbers. To record it again after an intended change of the environment:

    python -m tools.tests.test_default_path_unchanged
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

CONFIG_DIR = pathlib.Path("rl_train/train/train_configs")
RECORDED = pathlib.Path(__file__).parent / "data/default_path_returns.json"
CONFIGS = ["imitation_tutorial_22_separated_net_partial_obs", "imitation_tutorial_22_separated_net_speed_control"]
EPISODES = 4
STEPS = 20


def _rollout(name: str) -> dict:
    """Return of every episode, and the last observation of each, under seeded random actions."""
    from rl_train.envs.environment_handler import EnvironmentHandler
    from rl_train.utils.data_types import DictionableDataclass

    raw = json.loads((CONFIG_DIR / f"{name}.json").read_text())
    config = DictionableDataclass.create(EnvironmentHandler.get_config_type_from_session_id(raw["env_params"]["env_id"]), raw)
    config.env_params.num_envs = 1
    config.env_params.seed = 3
    env = EnvironmentHandler.create_environment(config, is_rendering_on=False)
    rng = np.random.default_rng(3)
    returns, observations = [], []
    for _ in range(EPISODES):
        env.reset()
        total = 0.0
        for _ in range(STEPS):
            observation, reward, terminated, truncated, _ = env.step(rng.uniform(-1, 1, env.action_space.shape))
            total += float(np.squeeze(reward))
            if terminated or truncated:
                break
        returns.append(total)
        observations.append(np.asarray(observation, dtype=float).tolist())
    env.close()
    return {"returns": returns, "last_observations": observations}


@pytest.mark.parametrize("name", CONFIGS)
def test_same_seed_same_returns_as_before_the_hooks(name):
    recorded = json.loads(RECORDED.read_text())[name]
    now = _rollout(name)
    # Not exact, because the floating-point result depends slightly on the processor and the platform.
    np.testing.assert_allclose(now["returns"], recorded["returns"], rtol=1e-6)
    np.testing.assert_allclose(now["last_observations"], recorded["last_observations"], rtol=0, atol=1e-6)


if __name__ == "__main__":
    RECORDED.write_text(json.dumps({name: _rollout(name) for name in CONFIGS}, indent=1) + "\n")
