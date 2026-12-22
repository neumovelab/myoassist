"""Observations, reward terms and environment classes that live outside the core package.

The terrain height map tutorial (docs/examples/terrain_height_map) is the example under test. It is reached
only through its config, so these tests also show that no core file has to know about it.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch
from stable_baselines3.common.callbacks import BaseCallback

from tools.tests.conftest import REPO_ROOT

TUTORIAL_DIR = REPO_ROOT / "docs/examples/terrain_height_map"
IMITATION = REPO_ROOT / "rl_train/train/train_configs/imitation_tutorial_22_separated_net_partial_obs.json"
DEFAULT_SIZE = 44
MAP_SIZE = 15


def _tutorial() -> dict:
    return json.loads((TUTORIAL_DIR / "config.json").read_text())


def _create(raw: dict, *, num_envs: int = 1, seed: int = 3):
    """The config, the environment and the model that run_train builds from `raw`."""
    from rl_train.envs.environment_handler import EnvironmentHandler
    from rl_train.utils.data_types import DictionableDataclass

    config = DictionableDataclass.create(EnvironmentHandler.get_config_type_from_session_id(raw["env_params"]["env_id"]), raw)
    config.env_params.num_envs = num_envs
    config.env_params.seed = seed
    config.ppo_params.n_steps = 256
    config.ppo_params.batch_size = 256
    env = EnvironmentHandler.create_environment(config, is_rendering_on=False)
    return config, env, EnvironmentHandler.get_stable_baselines3_model(config, env)


def _env(raw: dict):
    return _create(raw)[1].unwrapped


def test_height_map_follows_the_default_observation_and_matches_the_terrain():
    from myoassist_terrains.config import config_from_dict
    from myoassist_terrains.surface import TerrainSurface

    from docs.examples.terrain_height_map.height_map import AHEAD, MAX_DEPTH, SIDEWAYS

    env = _env(_tutorial())
    assert env.observation_space.shape == (DEFAULT_SIZE + MAP_SIZE,)

    surface = TerrainSurface(config_from_dict(json.loads((TUTORIAL_DIR / "terrain.json").read_text())))
    env.reset()
    pelvis = env.sim.data.body("pelvis").xpos
    points = [(x, y) for x in AHEAD for y in SIDEWAYS]
    seen = []
    # Over the flat tile, the slope and the stairs. No grid point is on the edge of a step.
    for x in (-6.03, -2.53, -0.53, 0.47, 2.53, 3.47, 4.93):
        env.sim.data.joint("pelvis_tx").qpos[0] = x
        env.sim.forward()
        heights = env.get_obs()[DEFAULT_SIZE:] + pelvis[2]
        expected = [surface.height_at(pelvis[0] + dx, pelvis[1] + dy) for dx, dy in points]
        np.testing.assert_allclose(heights, expected, atol=1e-3)
        seen.extend(heights)
    assert np.ptp(seen) > 0.4, "the grid must cross the stairs, or the check above says little"

    env.sim.data.joint("pelvis_tx").qpos[0] = 30.0
    env.sim.forward()
    np.testing.assert_array_equal(env.get_obs()[DEFAULT_SIZE:], -MAX_DEPTH)


def test_height_map_reaches_only_the_networks_that_list_it():
    _, _, model = _create(_tutorial())
    observation = torch.zeros((1, DEFAULT_SIZE + MAP_SIZE))
    changed = observation.clone()
    changed[:, DEFAULT_SIZE:] = 1.0

    def outputs(obs):
        with torch.no_grad():
            return model.policy.get_distribution(obs).distribution.mean[0], model.policy.predict_values(obs)

    (action, value), (action_changed, value_changed) = outputs(observation), outputs(changed)
    n_muscle = 22
    assert not torch.equal(action[:n_muscle], action_changed[:n_muscle])
    torch.testing.assert_close(action[n_muscle:], action_changed[n_muscle:], rtol=0, atol=0)
    assert not torch.equal(value, value_changed)


def test_extra_reward_is_weighted_logged_and_added():
    env = _env(_tutorial())
    env.reset()
    rng = np.random.default_rng(0)
    for _ in range(5):
        env.step(rng.uniform(-1, 1, env.sim.model.nu))
    rewards = env.get_reward_dict(env.get_obs_dict(env.sim))
    expected = -(env.sim.data.joint("pelvis_tilt").qvel[0] ** 2)
    assert rewards["pelvis_tilt_rate_penalty"] == pytest.approx(expected) and expected < 0
    assert env.rwd_keys_wt["pelvis_tilt_rate_penalty"] == 0.01
    total = sum(weight * np.squeeze(rewards[key]) for key, weight in env.rwd_keys_wt.items())
    assert np.squeeze(rewards["dense"]) == pytest.approx(total)


class _Record(BaseCallback):
    def _init_callback(self):
        self.rewards, self.observations = [], []

    def _on_step(self) -> bool:
        self.rewards.append(self.locals["rewards"].copy())
        self.observations.append(self.locals["new_obs"].copy())
        return True


def _train(raw: dict, steps: int, *, num_envs: int = 1):
    _, env, model = _create(raw, num_envs=num_envs)
    record = _Record()
    model.learn(steps, callback=record)
    env.close()
    return np.array(record.rewards), np.array(record.observations), model


def test_an_unrouted_observation_changes_nothing_else():
    """Same seed, with and without the hook: the default entries and every reward are identical."""
    raw = json.loads(IMITATION.read_text())
    with_hook = copy.deepcopy(raw)
    with_hook["env_params"]["extra_observations"] = _tutorial()["env_params"]["extra_observations"]
    rewards, observations, _ = _train(raw, 1024)
    hook_rewards, hook_observations, _ = _train(with_hook, 1024)
    np.testing.assert_array_equal(rewards, hook_rewards)
    np.testing.assert_array_equal(observations, hook_observations[..., :DEFAULT_SIZE])
    assert hook_observations.shape[-1] == DEFAULT_SIZE + MAP_SIZE


def test_tutorial_trains():
    rewards, _, model = _train(_tutorial(), 2048, num_envs=2)
    assert rewards.size == 2048 and np.isfinite(rewards).all()
    assert all(torch.isfinite(p).all() for p in model.policy.parameters())


USER_ENV = """
from gymnasium.envs.registration import register
from rl_train.envs.myoassist_leg_imitation_exo import MyoAssistLegImitationExo

class MyWalk(MyoAssistLegImitationExo):
    def get_obs_dict(self, sim):
        obs_dict = super().get_obs_dict(sim)
        obs_dict["target_velocity"] = obs_dict["target_velocity"] + 100.0
        return obs_dict

register(id="MyWalk-v0", entry_point=f"{__name__}:MyWalk", max_episode_steps=1000)
"""


def test_a_users_environment_class_trains_by_its_id_alone(tmp_path, monkeypatch):
    from rl_train.train.policies.rl_agent_exo import HumanExoActorCriticPolicy

    (tmp_path / "users_env_module.py").write_text(USER_ENV)
    monkeypatch.syspath_prepend(tmp_path)
    raw = json.loads(IMITATION.read_text())
    raw["env_params"]["env_id"] = "users_env_module:MyWalk-v0"
    # Two environments, so the class is also found in the worker processes.
    _, observations, model = _train(raw, 1024, num_envs=2)
    assert isinstance(model.policy, HumanExoActorCriticPolicy)
    np.testing.assert_allclose(observations[..., -1], 101.25)


def _with(section: str, entry: dict) -> dict:
    raw = json.loads(IMITATION.read_text())
    raw["env_params"][section] = [entry]
    return raw


FUNCTION = "docs.examples.terrain_height_map.height_map:terrain_heights"


@pytest.mark.parametrize(
    "raw, message",
    [
        (_with("extra_observations", {"name": "act", "size": 15, "function": FUNCTION}), "already used"),
        (_with("extra_observations", {"name": "map", "size": 14, "function": FUNCTION}), "has size 14"),
        (_with("extra_observations", {"name": "map", "function": FUNCTION}), "takes exactly the fields"),
        (_with("extra_observations", {"name": "map", "size": 15, "function": "height_map"}), "module:function"),
        (_with("extra_rewards", {"name": "forward_reward", "weight": 1.0, "function": FUNCTION}), "already used"),
    ],
)
def test_a_wrong_entry_stops_at_start_up(raw, message):
    with pytest.raises(AssertionError, match=message):
        _create(raw)


def test_an_unknown_reward_key_stops_at_start_up():
    raw = json.loads(IMITATION.read_text())
    raw["env_params"]["reward_keys_and_weights"]["foward_reward"] = 1.0
    with pytest.raises(AssertionError, match="foward_reward"):
        _create(raw)
