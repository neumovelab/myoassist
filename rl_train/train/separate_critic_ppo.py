"""PPO with one critic per agent, for a config that gives the human and the device their own critics.

With the shared critic (`common_critic`, the default) the human and device actors form one policy: one
value estimate, one advantage and one probability ratio over the whole action, which is PPO as
Stable-Baselines3 implements it. This class trains each agent as its own PPO learner on the reward they
share. Agent k (the actors its critic lists in `critic_of`) has its own value V_k, its own GAE advantage
A_k computed from V_k, and its own ratio r_k over the actuators it drives:

    policy loss = -mean over samples and agents of min(r_k A_k, clip(r_k) A_k)
    value loss  =  mean over samples and agents of (V_k - R_k)^2

These are the losses of MAPPO (Yu et al. 2022, NeurIPS Datasets and Benchmarks, Appendix A) with a
separate actor and critic per agent, which the paper allows for and which agents with different action
spaces need. What each critic observes is the config's choice: the full observation for both is a
centralized critic (MAPPO), the actor's own observation is a local one (IPPO, de Witt et al. 2020).

The update is SB3's own `PPO.train`. The buffer hands it one entry per sample and agent, so its means run
over both, and `target_kl` then compares with the KL divergence per agent averaged over the agents. With
one critic over every actor the result is identical to SB3's PPO, which the tests check.
"""

from __future__ import annotations

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.utils import obs_as_tensor

from rl_train.train.policies.network_index_handler import separate_critic_names


class PerAgentRolloutBuffer(RolloutBuffer):
    """Rollout buffer whose rewards, values, log-probabilities and advantages have one column per agent."""

    def __init__(self, *args, n_agents: int, **kwargs):
        self.n_agents = n_agents
        super().__init__(*args, **kwargs)

    def reset(self) -> None:
        super().reset()
        for name in ("rewards", "returns", "values", "log_probs", "advantages"):
            setattr(self, name, np.zeros((self.buffer_size, self.n_envs, self.n_agents), dtype=np.float32))

    def add(self, obs, action, reward, episode_start, value, log_prob) -> None:
        """As in SB3, with `reward`, `value` and `log_prob` of shape [envs, agents]."""
        self.observations[self.pos] = obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.episode_starts[self.pos] = episode_start
        self.values[self.pos] = value.cpu().numpy()
        self.log_probs[self.pos] = log_prob.cpu().numpy()
        self.pos += 1
        self.full = self.pos == self.buffer_size

    def compute_returns_and_advantage(self, last_values: th.Tensor, dones: np.ndarray) -> None:
        """GAE per agent, from the agent's own values."""
        next_values = last_values.cpu().numpy()
        next_non_terminal = 1.0 - dones.astype(np.float32)[:, None]
        last_gae_lam = 0
        for step in reversed(range(self.buffer_size)):
            delta = self.rewards[step] + self.gamma * next_values * next_non_terminal - self.values[step]
            last_gae_lam = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam
            next_values = self.values[step]
            next_non_terminal = 1.0 - self.episode_starts[step][:, None]
        self.returns = self.advantages + self.values

    def _get_samples(self, batch_inds, env=None):
        """The minibatch with every per-agent quantity flattened to [samples x agents].

        Advantages are normalized here, per agent, because `PPO.train` would normalize all agents
        together. The algorithm switches that normalization off.
        """
        samples = super()._get_samples(batch_inds, env)
        columns = samples.advantages.reshape(-1, self.n_agents).unbind(dim=1)
        normalized = [(column - column.mean()) / (column.std() + 1e-8) for column in columns]
        return samples._replace(advantages=th.stack(normalized, dim=1).flatten())


class SeparateCriticPPO(PPO):
    """PPO for a policy whose values and log-probabilities have one column per agent (see the module docstring)."""

    def _setup_model(self) -> None:
        assert not self.use_sde, "use_sde is not implemented for separate critics"
        critics = separate_critic_names(self.policy_kwargs["custom_policy_params"]["net_indexing_info"])
        assert critics, "the policy has a shared critic; use stable_baselines3.PPO"
        self.rollout_buffer_class = PerAgentRolloutBuffer
        self.rollout_buffer_kwargs = {"n_agents": len(critics)}
        self.normalize_advantage = False  # the buffer normalizes per agent
        super()._setup_model()

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps: int) -> bool:
        """SB3's `collect_rollouts` for continuous actions without state-dependent exploration.

        The one difference: an episode cut off by a time limit is bootstrapped with each agent's own
        value of its last state.
        """
        self.policy.set_training_mode(False)
        rollout_buffer.reset()
        callback.on_rollout_start()

        for _ in range(n_rollout_steps):
            with th.no_grad():
                actions, values, log_probs = self.policy(obs_as_tensor(self._last_obs, self.device))
            actions = actions.cpu().numpy()
            clipped_actions = np.clip(actions, self.action_space.low, self.action_space.high)
            new_obs, rewards, dones, infos = env.step(clipped_actions)
            self.num_timesteps += env.num_envs

            callback.update_locals(locals())
            if not callback.on_step():
                return False
            self._update_info_buffer(infos, dones)

            agent_rewards = np.repeat(rewards[:, None].astype(np.float32), rollout_buffer.n_agents, axis=1)
            for idx, done in enumerate(dones):
                if done and infos[idx].get("TimeLimit.truncated", False):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                    with th.no_grad():
                        agent_rewards[idx] += self.gamma * self.policy.predict_values(terminal_obs)[0].cpu().numpy()

            rollout_buffer.add(self._last_obs, actions, agent_rewards, self._last_episode_starts, values, log_probs)
            self._last_obs = new_obs
            self._last_episode_starts = dones

        with th.no_grad():
            last_values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))
        rollout_buffer.compute_returns_and_advantage(last_values=last_values, dones=dones)
        callback.update_locals(locals())
        callback.on_rollout_end()
        return True
