import torch
import torch.nn as nn


from gymnasium import spaces
import torch as th


import rl_train.train.train_configs.config as myoassist_config
from rl_train.train.policies.network_index_handler import SHARED_CRITIC, NetworkIndexHandler, separate_critic_names
from rl_train.train.train_configs.config_imiatation_exo import ExoImitationTrainSessionConfig
from rl_train.train.policies.rl_agent_base import BasePPOCustomNetwork, BaseCustomActorCriticPolicy

# Runtime autograd flag, read during backward -- unaffected by import order.
torch.autograd.set_detect_anomaly(True)

# Right first, so "the right leg's own ordering" is the one the shared network is sized from.
_SHARED_SIDE_EXO_NETS = ("exo_actor_r", "exo_actor_l")


class CustomNetworkHumanExo(BasePPOCustomNetwork):
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        custom_policy_params: ExoImitationTrainSessionConfig.PolicyParams.CustomPolicyParams,
    ):
        super().__init__(observation_space, action_space, custom_policy_params)

    def forward_actor(self, obs: th.Tensor) -> th.Tensor:
        network_output_dict = {
            name: net(self.network_index_handler.map_observation_to_network(obs, name)) for name, net in self.actor_nets.items()
        }
        return self.network_index_handler.map_network_to_action(network_output_dict)

    def forward_critic(self, obs: th.Tensor) -> th.Tensor:
        """State values: [batch, 1] from the shared critic, [batch, agents] from separate ones."""
        if not self.separate_critics:
            return self.value_net(self.network_index_handler.map_observation_to_network(obs, SHARED_CRITIC))
        values = [
            getattr(self, f"value_net_{name}")(self.network_index_handler.map_observation_to_network(obs, name))
            for name in self.separate_critics
        ]
        return th.cat(values, dim=1)

    def sum_per_agent(self, per_actuator: th.Tensor) -> th.Tensor:
        """Sum a [batch, actuators] quantity over the actuators of each agent, [batch, agents]."""
        return th.stack([per_actuator[:, indices].sum(dim=1) for indices in self.agent_action_indices], dim=1)

    def _build_actor_mlp(self, net_name: str) -> nn.Sequential:
        """Tanh MLP sized from the config's index mappings for `net_name`."""
        layers = []
        last_dim = self.network_index_handler.get_observation_num(net_name)
        for dim in self.net_arch[net_name]:
            layers.append(nn.Linear(last_dim, dim))
            layers.append(nn.Tanh())
            last_dim = dim
        layers.append(nn.Linear(last_dim, self.network_index_handler.get_action_num(net_name)))
        layers.append(nn.Tanh())
        return nn.Sequential(*layers)

    def _single_actor_indexing(self) -> dict:
        """Index mapping for one actor and one critic over the full observation and action."""
        actor_names = [name for name in self.net_arch if name != SHARED_CRITIC]
        assert len(actor_names) == 1, (
            f"net_arch names {len(actor_names)} actors {actor_names}; without net_indexing_info there must be "
            f"exactly one, because nothing says which observations and actuators each would get"
        )
        n_obs, n_act = self.observation_space.shape[0], self.action_space.shape[0]
        observation = [{"type": "range", "range": [0, n_obs]}]
        action = [{"type": "range_mapping", "range_net": [0, n_act], "range_action": [0, n_act]}]
        return {actor_names[0]: {"observation": observation, "action": action}, SHARED_CRITIC: {"observation": observation}}

    def _uses_shared_side_exo(self) -> bool:
        """True when the config asks for one exo network applied to each leg in turn.

        A single `exo_actor` reading both legs and emitting both exo commands is free to
        ignore the left/right structure, and measurably does: in the best 30M Tutorial run
        the two exo commands correlate near zero lag in absolute time, so one command lands
        at push-off on one leg and at early stance on the other, half a cycle away.

        Declaring `exo_actor_r` and `exo_actor_l` instead builds *one* network and applies it
        to each leg with that leg's own inputs first, so `Exo_L(s) == Exo_R(mirror(s))` holds
        by construction rather than being asked for by a penalty that reward can outbid. This
        is the `NET` arm of Abdolhosseini et al. 2019, *On Learning Symmetric Locomotion*.
        """
        present = [name in self.net_indexing_info for name in _SHARED_SIDE_EXO_NETS]
        assert len(set(present)) == 1, (
            f"declare both of {_SHARED_SIDE_EXO_NETS} or neither; got "
            f"{[n for n, p in zip(_SHARED_SIDE_EXO_NETS, present) if p]}"
        )
        if present[0]:
            assert "exo_actor" not in self.net_indexing_info, (
                "config declares both the single exo_actor and the per-side exo actors; "
                "the exo action slots would be written twice"
            )
        return present[0]

    def reset_policy_networks(self):
        """Build one actor per `net_indexing_info` entry that has an `action` list.

        Which actors exist is the config's choice. `human_actor` with `exo_actor` (or the
        shared-weight pair `exo_actor_r`/`exo_actor_l`) splits human and device; any other name
        builds one more actor. With no `net_indexing_info` at all, the one actor named in
        `net_arch` reads every observation and drives every actuator, human and device alike.
        `reset_value_network` builds the critics. EnvironmentHandler._validate_action_layout checks
        that declared actors together drive every actuator.
        """
        if not self.net_indexing_info:
            self.net_indexing_info = self._single_actor_indexing()
        self.network_index_handler = NetworkIndexHandler(self.net_indexing_info, self.observation_space, self.action_space)
        actor_names = [name for name, info in self.net_indexing_info.items() if "action" in info]
        assert actor_names, (
            f"net_indexing_info declares no actor (no entry with an 'action' list): {list(self.net_indexing_info)}"
        )
        missing_arch = [name for name in actor_names if name not in self.net_arch and name != _SHARED_SIDE_EXO_NETS[1]]
        assert not missing_arch, f"net_arch has no layer widths for actor(s) {missing_arch}"

        # Attribute names are kept from the fixed human/exo layout so saved checkpoints still load.
        actor_nets = {}
        if "human_actor" in actor_names:
            self.human_policy_net = self._build_actor_mlp("human_actor")
            actor_nets["human_actor"] = self.human_policy_net

        if self._uses_shared_side_exo():
            right, left = _SHARED_SIDE_EXO_NETS
            # Necessary for the two sides to be each other's mirror: same inputs, reordered.
            # The full check -- that the left order really is the mirror permutation of the
            # right -- needs the composed model's names and lives in the config generator.
            index_sets = {
                name: sorted(i for block in self.net_indexing_info[name]["observation"] for i in block["index"])
                for name in _SHARED_SIDE_EXO_NETS
            }
            assert index_sets[right] == index_sets[left], (
                f"per-side exo actors must read the same observations in mirrored order; "
                f"right reads {index_sets[right]}, left reads {index_sets[left]}"
            )
            assert self.network_index_handler.get_action_num(right) == self.network_index_handler.get_action_num(left), (
                "per-side exo actors must emit the same number of commands"
            )
            if left in self.net_arch:
                assert self.net_arch[left] == self.net_arch[right], (
                    f"per-side exo actors share weights, so they cannot have different widths: "
                    f"{self.net_arch[right]} vs {self.net_arch[left]}"
                )
            # One module object under both names: `parameters()` deduplicates by identity, so
            # the optimizer sees a single copy and both legs are driven by the same weights.
            shared_exo_net = self._build_actor_mlp(right)
            self.exo_policy_net_right = shared_exo_net
            self.exo_policy_net_left = shared_exo_net
            actor_nets[right] = shared_exo_net
            actor_nets[left] = shared_exo_net
        elif "exo_actor" in actor_names:
            self.exo_policy_net = self._build_actor_mlp("exo_actor")
            actor_nets["exo_actor"] = self.exo_policy_net

        for name in actor_names:
            if name not in actor_nets:
                net = self._build_actor_mlp(name)
                setattr(self, f"actor_net_{name}", net)
                actor_nets[name] = net

        self.actor_nets = actor_nets

    def _build_critic_mlp(self, net_name: str) -> nn.Sequential:
        value_layers = []
        value_last_dim = self.network_index_handler.get_observation_num(net_name)

        for dim in self.net_arch[net_name]:
            value_layers.append(nn.Linear(value_last_dim, dim))
            value_layers.append(nn.Tanh())
            value_last_dim = dim

        value_layers.append(nn.Linear(value_last_dim, 1))
        return nn.Sequential(*value_layers)

    def reset_value_network(self):
        """Build the shared `common_critic`, or one critic per agent (see `separate_critic_names`)."""
        self.separate_critics = separate_critic_names(self.net_indexing_info)
        if not self.separate_critics:
            self.value_net = self._build_critic_mlp(SHARED_CRITIC)
            return

        for name in self.separate_critics:
            setattr(self, f"value_net_{name}", self._build_critic_mlp(name))
        self.agent_action_indices = [
            self.network_index_handler.get_action_indices(self.net_indexing_info[name]["critic_of"])
            for name in self.separate_critics
        ]
        driven = sorted(i for indices in self.agent_action_indices for i in indices)
        assert len(driven) == len(set(driven)), f"two agents drive the same actuator, so neither owns its reward: {driven}"


class HumanExoActorCriticPolicy(BaseCustomActorCriticPolicy):
    def _get_custom_policy_type(self):
        return ExoImitationTrainSessionConfig.PolicyParams.CustomPolicyParams

    def _build_policy_network(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        custom_policy_params: myoassist_config.TrainSessionConfigBase.PolicyParams.CustomPolicyParams,
    ) -> BasePPOCustomNetwork:
        return CustomNetworkHumanExo(observation_space, action_space, custom_policy_params)

    def forward(self, obs: th.Tensor, deterministic: bool = False):
        """Forward pass that pins the action slots the config declares constant."""
        mean_actions = self.policy_network.forward_actor(obs)
        value = self.policy_network.forward_critic(obs)

        distribution = self.action_dist.proba_distribution(mean_actions, self.log_std)

        actions = distribution.get_actions(deterministic=deterministic)
        actions = self.policy_network.network_index_handler.mask_default_value(actions)

        if self.policy_network.separate_critics:
            log_prob = self.policy_network.sum_per_agent(distribution.distribution.log_prob(actions))
        else:
            log_prob = distribution.log_prob(actions)
        return actions, value, log_prob

    def evaluate_actions(self, obs: th.Tensor, actions: th.Tensor):
        """As in the base class. Separate critics give one entry per sample and agent, flattened, in the
        order of the minibatches of `PerAgentRolloutBuffer`."""
        if not self.policy_network.separate_critics:
            return super().evaluate_actions(obs, actions)
        mean_actions, values = self.policy_network(obs)
        distribution = self.action_dist.proba_distribution(mean_actions, self.log_std).distribution
        log_prob = self.policy_network.sum_per_agent(distribution.log_prob(actions))
        entropy = self.policy_network.sum_per_agent(distribution.entropy())
        return values.flatten(), log_prob.flatten(), entropy.flatten()

    def reset_network(self, reset_shared_net: bool = False, reset_policy_net: bool = False, reset_value_net: bool = False):
        """Reset the networks if specified"""
        if reset_policy_net:
            print("Resetting policy network")
            self.policy_network.reset_policy_networks()
        if reset_value_net:
            print("Resetting value network")
            self.policy_network.reset_value_network()
