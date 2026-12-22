import torch as th
from gymnasium import spaces

SHARED_CRITIC = "common_critic"


def separate_critic_names(net_indexing_info: dict) -> list[str]:
    """The critics of a config that gives each agent its own, or [] for the shared `common_critic`.

    A critic is an entry with `critic_of`, the list of the actors it evaluates. Those actors are one
    agent. Together the critics must cover every actor exactly once.
    """
    critics = [name for name, info in net_indexing_info.items() if "critic_of" in info]
    if not critics:
        return []
    assert SHARED_CRITIC not in net_indexing_info, f"config declares both {SHARED_CRITIC} and separate critics {critics}"
    evaluated = sorted(actor for name in critics for actor in net_indexing_info[name]["critic_of"])
    actors = sorted(name for name, info in net_indexing_info.items() if "action" in info)
    assert evaluated == actors, f"critic_of must list every actor exactly once; the actors are {actors}, listed are {evaluated}"
    return critics


class NetworkIndexHandler:
    def __init__(
        self,
        net_indexing_info: dict,
        observation_space: spaces.Space,
        action_space: spaces.Space,
    ):
        self.net_indexing_info = net_indexing_info
        self.observation_space = observation_space
        self.action_space = action_space
        # Constant action overrides are fixed by the config, so resolve them once here
        # rather than rescanning net_indexing_info on every forward pass. Entries with no
        # "action" list (the critic) contribute nothing.
        self._constant_action_overrides = [
            (mapping["range_action"][0], mapping["range_action"][1], mapping["default_value"])
            for net in net_indexing_info.values()
            for mapping in net.get("action", [])
            if mapping["type"] == "constant"
        ]

    def get_observation_num(self, net_name: str):
        human_observation_num = 0
        for net_indexing_info in self.net_indexing_info[net_name]["observation"]:
            if net_indexing_info["type"] == "range":
                start_inclusive, end_exclusive = net_indexing_info["range"]
                human_observation_num += end_exclusive - start_inclusive
            elif net_indexing_info["type"] == "index":  # specifying index of observation
                human_observation_num += len(net_indexing_info["index"])
        return human_observation_num

    def get_action_num(self, net_name: str):
        human_action_num = 0
        for net_indexing_info in self.net_indexing_info[net_name]["action"]:
            if net_indexing_info["type"] == "range_mapping":
                start_inclusive_net, end_exclusive_net = net_indexing_info["range_net"]
                start_inclusive_action, end_exclusive_action = net_indexing_info["range_action"]
                human_action_num += end_exclusive_action - start_inclusive_action
            elif net_indexing_info["type"] == "index_mapping":  # specifying index of action
                human_action_num += len(net_indexing_info["index"])
            elif net_indexing_info["type"] == "constant":
                # For constant type, no network output is needed
                # The constant value will be applied directly to the action
                pass
        return human_action_num

    def get_action_indices(self, net_names: list[str]) -> list[int]:
        """Action slots that the outputs of these networks fill."""
        indices = []
        for mapping in (mapping for name in net_names for mapping in self.net_indexing_info[name]["action"]):
            if mapping["type"] == "range_mapping":
                indices.extend(range(*mapping["range_action"]))
            elif mapping["type"] == "index_mapping":
                indices.extend(mapping["index"])
        return sorted(indices)

    def map_observation_to_network(self, observation: th.Tensor, net_name: str):
        observation_num = self.get_observation_num(net_name)
        # Create result tensor on the same device as observation
        result = th.zeros(observation.shape[0], observation_num, device=observation.device)
        current_index = 0
        for net_indexing_info in self.net_indexing_info[net_name]["observation"]:
            if net_indexing_info["type"] == "range":
                start_inclusive, end_exclusive = net_indexing_info["range"]
                result[:, current_index : current_index + end_exclusive - start_inclusive] = observation[
                    :, start_inclusive:end_exclusive
                ]
                current_index += end_exclusive - start_inclusive
            elif net_indexing_info["type"] == "index":  # specifying index of observation
                # Read the listed observation indices, in the listed order, which is what
                # makes this type useful: a "range" can only take a contiguous block in its
                # existing order, so reordering (e.g. feeding a sub-policy the right leg
                # before the left, to match its action slots) needs this.
                indices = net_indexing_info["index"]
                result[:, current_index : current_index + len(indices)] = observation[:, indices]
                current_index += len(indices)
        # do not check observation length since it could be different if there is void
        # if observation.shape[1] != observation_num:
        #     raise ValueError(f"Observation length {observation.shape[1]} does not match expected length {observation_num}")
        return result

    def mask_default_value(self, action: th.Tensor):
        """Overwrite the action slots the config pins to a constant.

        Takes only the action tensor: the overrides depend on the config, never on what the
        networks produced. This used to take a ``{net_name: output}`` dict and read only its
        keys, which made callers compute network outputs that were then discarded.
        """
        for start_inclusive_action, end_exclusive_action, default_value in self._constant_action_overrides:
            action[:, start_inclusive_action:end_exclusive_action] = default_value
        return action

    def map_network_to_action(self, network_output_dict: dict[str, th.Tensor]):
        action_num = 0
        batch_size = 0
        device = None
        # print(f'{network_output_dict=}')
        # First pass: validate all outputs are on the same device
        for network_name, network_output in network_output_dict.items():
            if device is None:
                device = network_output.device
            elif device != network_output.device:
                raise ValueError(f"All network outputs must be on the same device. Found {device} and {network_output.device}")

            action_num += self.get_action_num(network_name)
            if batch_size == 0:
                batch_size = network_output.shape[0]
            else:
                if batch_size != network_output.shape[0]:
                    raise ValueError(f"Batch size {network_output.shape[0]} does not match expected batch size {batch_size}")

        # Create result tensor on the same device as network outputs
        result = th.zeros(batch_size, self.action_space.shape[0], device=device)

        for network_name, network_output in network_output_dict.items():
            for net_indexing_info in self.net_indexing_info[network_name]["action"]:
                if net_indexing_info["type"] == "range_mapping":
                    start_inclusive_net, end_exclusive_net = net_indexing_info["range_net"]
                    start_inclusive_action, end_exclusive_action = net_indexing_info["range_action"]
                    result[:, start_inclusive_action:end_exclusive_action] = network_output[
                        :, start_inclusive_net:end_exclusive_net
                    ]
                elif net_indexing_info["type"] == "index_mapping":
                    result[:, net_indexing_info["index"]] = network_output[:, net_indexing_info["index"]]
                elif net_indexing_info["type"] == "constant":
                    start_inclusive_action, end_exclusive_action = net_indexing_info["range_action"]
                    result[:, start_inclusive_action:end_exclusive_action] = net_indexing_info["default_value"]
        return result
