"""One seed fixes a training run: same seed, same returns; another seed, other returns.

Checked for a run from scratch and for one that continues from a saved policy, which is how the
speed-control example is trained. Both run on the CPU, where the match is exact; GPU kernels are not
bitwise reproducible.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from stable_baselines3.common.callbacks import BaseCallback

from tools.tests.conftest import REPO_ROOT

CONFIG_DIR = REPO_ROOT / "rl_train/train/train_configs"
IMITATION = CONFIG_DIR / "imitation_tutorial_22_separated_net_partial_obs.json"
SPEED_CONTROL = CONFIG_DIR / "imitation_tutorial_22_separated_net_speed_control.json"
TOTAL_TIMESTEPS = 10_240


class _RecordRewards(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rewards = []

    def _on_step(self) -> bool:
        self.rewards.append(self.locals["rewards"].copy())
        return True


def _train(config_path, seed: int, *, prev_policy=None, save_to=None):
    """Train briefly and return every step's reward and the final policy parameters."""
    from rl_train.envs.environment_handler import EnvironmentHandler
    from rl_train.train.train_configs.config_imiatation_exo import ExoImitationTrainSessionConfig
    from rl_train.utils.data_types import DictionableDataclass

    config = DictionableDataclass.create(ExoImitationTrainSessionConfig, json.loads(config_path.read_text()))
    config.env_params.num_envs = 4
    config.env_params.seed = seed
    config.env_params.prev_trained_policy_path = None if prev_policy is None else str(prev_policy)
    config.ppo_params.batch_size = 1024
    env = EnvironmentHandler.create_environment(config, is_rendering_on=False)
    model = EnvironmentHandler.get_stable_baselines3_model(config, env)
    assert model.seed == seed, "a continued run must take the config's seed, not the one saved in the checkpoint"
    record = _RecordRewards()
    model.learn(total_timesteps=TOTAL_TIMESTEPS, reset_num_timesteps=False, callback=record)
    env.close()
    if save_to is not None:
        model.save(save_to)
    parameters = np.concatenate([p.detach().cpu().numpy().ravel() for p in model.policy.parameters()])
    return np.array(record.rewards), parameters


def _assert_seed_fixes_the_run(first, repeat, other_seed):
    assert first[0].size == TOTAL_TIMESTEPS
    np.testing.assert_array_equal(first[0], repeat[0])
    np.testing.assert_array_equal(first[1], repeat[1])
    assert not np.array_equal(first[0], other_seed[0])
    assert not np.array_equal(first[1], other_seed[1])


@pytest.fixture(scope="module")
def saved_policy(tmp_path_factory):
    return tmp_path_factory.mktemp("seed") / "stage1.zip"


@pytest.fixture(scope="module")
def first_run(saved_policy):
    return _train(IMITATION, seed=1, save_to=saved_policy)


def test_seed_fixes_a_run_from_scratch(first_run):
    _assert_seed_fixes_the_run(first_run, _train(IMITATION, seed=1), _train(IMITATION, seed=2))


def test_seed_fixes_a_run_that_continues_from_a_policy(first_run, saved_policy):
    runs = [_train(SPEED_CONTROL, seed=seed, prev_policy=saved_policy) for seed in (1, 1, 2)]
    _assert_seed_fixes_the_run(*runs)
