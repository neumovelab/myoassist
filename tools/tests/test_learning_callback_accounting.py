"""Per-term averages count whole episodes in the window where they finish."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rl_train.utils.learning_callback import BaseCustomLearningCallback


@pytest.fixture
def callback():
    cb = BaseCustomLearningCallback(log_rollout_freq=1, evaluate_freq=100, log_handler=Mock())
    cb.model = Mock(num_timesteps=0, logger=SimpleNamespace(name_to_value={}))
    cb.model.get_env.return_value = SimpleNamespace(num_envs=1)
    cb._init_callback()
    return cb


def step(cb, reward, *, done):
    cb.locals = {"rewards": np.array([reward]), "dones": [done], "infos": [{"rwd_dict": {"dense": reward}}]}
    cb._on_step()


def test_consecutive_episodes_count_each_term_once(callback):
    step(callback, 2, done=True)
    step(callback, 4, done=True)
    log = callback._on_rollout_end()
    assert log.average_reward_per_episode == 3
    assert log.average_reward_dict_per_episode == {"dense": 3}


def test_episode_spanning_log_write_keeps_both_parts(callback):
    step(callback, 10, done=False)
    first = callback._on_rollout_end()
    assert first.average_reward_dict_per_episode == {}

    step(callback, 20, done=True)
    second = callback._on_rollout_end()
    assert second.average_reward_per_episode == 30
    assert second.average_reward_dict_per_episode == {"dense": 30}
