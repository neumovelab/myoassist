"""SAC training and config-defined actor layouts.

Two things the config now decides without code changes:
  * the algorithm (`algorithm: "SAC"` builds SB3 SAC from `sac_params`), and
  * which actors the PPO policy has (no `net_indexing_info`: one actor and one critic for the
    whole human-device system; `human_actor` plus `exo_actor`: a split).
"""

from __future__ import annotations

import copy
import json

import pytest
import torch as th

from tools.tests.conftest import REPO_ROOT, build_env, take_a_few_ppo_steps

CONFIG_DIR = REPO_ROOT / "rl_train/train/train_configs"
SAC_CONFIG = CONFIG_DIR / "imitation_tutorial_22_sac.json"
SINGLE_CONFIG = CONFIG_DIR / "imitation_tutorial_22_single_net.json"
SPLIT_CONFIG = CONFIG_DIR / "imitation_tutorial_22_separated_net_partial_obs.json"


def _built_policy_network(config_path):
    from rl_train.envs.environment_handler import EnvironmentHandler

    config, env = build_env(config_path)
    net = EnvironmentHandler.get_stable_baselines3_model(config, env).policy.policy_network
    return config, env, net


def test_one_actor_and_one_critic_without_indexing():
    config, env, net = _built_policy_network(SINGLE_CONFIG)
    assert not config.policy_params.custom_policy_params.net_indexing_info
    assert list(net.actor_nets) == ["actor"]
    actor = net.actor_nets["actor"]
    assert (actor[0].in_features, actor[-2].out_features) == (env.observation_space.shape[0], env.action_space.shape[0])
    obs = th.randn(3, env.observation_space.shape[0])
    assert th.equal(net.forward_actor(obs), actor(obs)), "the one actor's output is not the action"
    assert take_a_few_ppo_steps(config, env) == "PPO"
    env.close()


def test_two_actors_without_indexing_are_refused(tmp_path):
    d = json.loads(SPLIT_CONFIG.read_text())
    del d["policy_params"]["custom_policy_params"]["net_indexing_info"]
    path = tmp_path / "ambiguous.json"
    path.write_text(json.dumps(d))
    with pytest.raises(AssertionError, match="exactly one"):
        _built_policy_network(path)


def test_sac_refuses_actor_routing(tmp_path):
    d = json.loads(SPLIT_CONFIG.read_text())
    d["algorithm"] = "SAC"
    path = tmp_path / "sac_split.json"
    path.write_text(json.dumps(d))
    with pytest.raises(AssertionError, match="net_indexing_info"):
        _built_policy_network(path)


def test_split_actor_layout_is_unchanged():
    config, env = build_env(SPLIT_CONFIG)
    from rl_train.envs.environment_handler import EnvironmentHandler

    net = EnvironmentHandler.get_stable_baselines3_model(config, env).policy.policy_network
    assert list(net.actor_nets) == ["human_actor", "exo_actor"]
    # The attribute names are what saved checkpoints' state dicts are keyed by.
    keys = {k.split(".")[0] for k in net.state_dict()}
    assert keys == {"human_policy_net", "exo_policy_net", "value_net"}
    env.close()


def test_ppo_seed_fixes_the_initial_weights():
    from rl_train.envs.environment_handler import EnvironmentHandler

    weights = []
    for _ in range(2):
        config, env = build_env(SPLIT_CONFIG)
        model = EnvironmentHandler.get_stable_baselines3_model(config, env)
        weights.append(copy.deepcopy(model.policy.state_dict()))
        env.close()
    assert all(th.equal(weights[0][k], weights[1][k]) for k in weights[0])


def test_sac_trains_saves_and_reloads(tmp_path):
    from rl_train.envs.environment_handler import EnvironmentHandler

    config, env = build_env(SAC_CONFIG)
    config.sac_params.learning_starts = 32
    config.sac_params.train_freq = 16
    config.sac_params.gradient_steps = 4
    config.sac_params.batch_size = 32
    config.sac_params.buffer_size = 1000
    model = EnvironmentHandler.get_stable_baselines3_model(config, env)
    assert type(model).__name__ == "SAC"
    model.learn(total_timesteps=96, progress_bar=False)
    assert model.num_timesteps >= 96

    path = tmp_path / "sac_model"
    model.save(path)
    reloaded = EnvironmentHandler.get_stable_baselines3_model(config, env, trained_model_path=str(path) + ".zip")
    obs = env.observation_space.sample()[None]
    a0, _ = model.predict(obs, deterministic=True)
    a1, _ = reloaded.predict(obs, deterministic=True)
    assert (a0 == a1).all()
    env.close()
