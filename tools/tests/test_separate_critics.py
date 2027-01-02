"""Shared and separate critics: which networks a config builds, and that the per-agent PPO is right.

The strongest check is `test_one_critic_over_every_actor_is_sb3_ppo`: the per-agent rollout collection,
buffer and policy, run with one critic that covers every actor, end at exactly the parameters SB3's PPO
reaches with the shared critic. It also fails if an SB3 upgrade changes the parts reimplemented here.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch as th
from gymnasium import spaces
from stable_baselines3.common.callbacks import BaseCallback

from rl_train.train.policies.network_index_handler import separate_critic_names
from rl_train.train.separate_critic_ppo import PerAgentRolloutBuffer
from tools.tests.conftest import REPO_ROOT, build_env

CONFIG_DIR = REPO_ROOT / "rl_train/train/train_configs"
SHARED = CONFIG_DIR / "imitation_tutorial_22_separated_net_partial_obs.json"
SEPARATE = CONFIG_DIR / "imitation_tutorial_22_separate_critics.json"


def _model(config_path, *, num_envs=1, **load):
    from rl_train.envs.environment_handler import EnvironmentHandler

    config, env = build_env(config_path, num_envs=num_envs)
    config.env_params.prev_trained_policy_path = load.pop("prev_policy", None)
    return env, EnvironmentHandler.get_stable_baselines3_model(config, env, **load)


def _edited(path, out, edit):
    config = json.loads(path.read_text())
    edit(config)
    out.write_text(json.dumps(config))
    return out


def test_the_two_configs_differ_only_in_their_critics():
    shared, separate = (json.loads(p.read_text()) for p in (SHARED, SEPARATE))
    for config in (shared, separate):
        params = config["policy_params"]["custom_policy_params"]
        for name in ("common_critic", "human_critic", "exo_critic"):
            params["net_arch"].pop(name, None)
            params["net_indexing_info"].pop(name, None)
    assert shared == separate


class _CountTruncations(BaseCallback):
    count = 0

    def _on_step(self) -> bool:
        self.count += sum(info.get("TimeLimit.truncated", False) for info in self.locals["infos"])
        return True


def test_one_critic_over_every_actor_is_sb3_ppo(tmp_path):
    def short_episodes(config):
        """Episodes that end at a time limit, whose last state both algorithms must bootstrap."""
        config["env_params"].update(custom_max_episode_steps=10, out_of_trajectory_threshold=100)

    def one_critic(config):
        short_episodes(config)
        params = config["policy_params"]["custom_policy_params"]
        params["net_arch"]["critic"] = params["net_arch"].pop("common_critic")
        critic = params["net_indexing_info"].pop("common_critic")
        params["net_indexing_info"]["critic"] = {**critic, "critic_of": ["human_actor", "exo_actor"]}

    runs = []
    for edit, algorithm in ((short_episodes, "PPO"), (one_critic, "SeparateCriticPPO")):
        env, model = _model(_edited(SHARED, tmp_path / f"{algorithm}.json", edit), num_envs=2)
        assert type(model).__name__ == algorithm
        truncations = _CountTruncations()
        model.learn(total_timesteps=512, progress_bar=False, callback=truncations)
        env.close()
        assert truncations.count > 10
        runs.append([p.detach().numpy().copy() for p in model.policy.parameters()])
    assert len(runs[0]) == len(runs[1])
    for shared, separate in zip(*runs):
        np.testing.assert_array_equal(shared, separate)


def test_each_agent_learns_from_its_own_critic():
    env, model = _model(SEPARATE)
    net = model.policy.policy_network
    assert net.separate_critics == ["human_critic", "exo_critic"]
    assert net.agent_action_indices == [list(range(22)), [22, 23]]

    obs = th.randn(5, env.observation_space.shape[0])
    actions, values, log_prob = model.policy(obs)
    assert values.shape == log_prob.shape == (5, 2)
    joint = model.policy.get_distribution(obs).log_prob(actions)
    th.testing.assert_close(log_prob.sum(dim=1), joint)

    # The exo agent's terms reach the exo networks only.
    flat_values, flat_log_prob, _ = model.policy.evaluate_actions(obs, actions.detach())
    (flat_values.reshape(5, 2)[:, 1].sum() + flat_log_prob.reshape(5, 2)[:, 1].sum()).backward()
    touched = {name.split(".")[0] for name, p in net.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    assert touched == {"exo_policy_net", "value_net_exo_critic"}
    assert (model.policy.log_std.grad[:22] == 0).all() and (model.policy.log_std.grad[22:] != 0).all()
    env.close()


def test_buffer_computes_the_advantage_of_each_agent():
    steps, envs, gamma, lam = 6, 3, 0.9, 0.8
    box = spaces.Box(-1, 1, (2,), np.float32)
    rng = np.random.default_rng(0)
    rewards, values = rng.normal(size=(steps, envs)), rng.normal(size=(steps, envs, 2))
    starts = rng.random((steps, envs)) < 0.3
    last_values, dones = rng.normal(size=(envs, 2)), np.array([True, False, False])
    buffer = PerAgentRolloutBuffer(steps, box, box, "cpu", gae_lambda=lam, gamma=gamma, n_envs=envs, n_agents=2)
    zeros = np.zeros((envs, 2))
    for t in range(steps):
        reward = np.repeat(rewards[t][:, None], 2, axis=1)
        buffer.add(zeros, zeros, reward, starts[t], th.as_tensor(values[t]), th.zeros(envs, 2))
    buffer.compute_returns_and_advantage(th.as_tensor(last_values), dones)

    for e in range(envs):
        for k in range(2):
            following = np.append(values[1:, e, k], last_values[e, k])
            ends = np.append(starts[1:, e], dones[e])
            delta = rewards[:, e] + gamma * following * ~ends - values[:, e, k]
            expected = [
                sum(delta[j] * (gamma * lam) ** (j - t) * np.all(~ends[t:j]) for j in range(t, steps)) for t in range(steps)
            ]
            np.testing.assert_allclose(buffer.advantages[:, e, k], expected, rtol=1e-4, atol=1e-6)

    (batch,) = buffer.get(steps * envs)
    advantages = batch.advantages.reshape(-1, 2)
    th.testing.assert_close(advantages.mean(dim=0), th.zeros(2), atol=1e-6, rtol=0)
    th.testing.assert_close(advantages.std(dim=0), th.ones(2))


def test_separate_critics_train_save_and_continue(tmp_path):
    env, model = _model(SEPARATE)
    before = copy.deepcopy(model.policy.state_dict())
    model.learn(total_timesteps=128, progress_bar=False)
    trained = model.policy.state_dict()
    for net in ("human_policy_net", "exo_policy_net", "value_net_human_critic", "value_net_exo_critic"):
        assert any(not th.equal(before[k], trained[k]) for k in trained if f".{net}." in k), f"{net} did not train"
    model.save(tmp_path / "model")

    _, reloaded = _model(SEPARATE, trained_model_path=str(tmp_path / "model"))
    obs = env.observation_space.sample()[None]
    np.testing.assert_array_equal(model.predict(obs, deterministic=True)[0], reloaded.predict(obs, deterministic=True)[0])
    _, continued = _model(SEPARATE, prev_policy=str(tmp_path / "model"))
    continued.learn(total_timesteps=64, reset_num_timesteps=False, progress_bar=False)
    with pytest.raises(AssertionError, match="the loaded policy has"):
        _model(SHARED, prev_policy=str(tmp_path / "model"))
    env.close()


@pytest.mark.parametrize(
    ("info", "message"),
    [
        ({"a": {"action": []}, "c": {"critic_of": ["a"]}, "common_critic": {}}, "both"),
        ({"a": {"action": []}, "b": {"action": []}, "c": {"critic_of": ["a"]}}, "exactly once"),
        ({"a": {"action": []}, "c": {"critic_of": ["a"]}, "d": {"critic_of": ["a"]}}, "exactly once"),
    ],
)
def test_incomplete_critic_layouts_are_refused(info, message):
    with pytest.raises(AssertionError, match=message):
        separate_critic_names(info)
