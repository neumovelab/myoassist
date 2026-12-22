# Extension Hooks

Add observations, reward terms and environment classes from your own code. None of this needs an edit
to MyoAssist. A complete example is the
[terrain height map tutorial](../examples/terrain_height_map/README.md).

## Observations

List them in `env_params.extra_observations`:

```json
"extra_observations": [
    {"name": "terrain_heights", "size": 15, "function": "my_package.sensors:terrain_heights"}
]
```

| Field | Meaning |
|-------|---------|
| `name` | Any name that is not already an observation entry |
| `size` | Number of values the function returns |
| `function` | `module:function`. It takes the environment and returns a flat array of `size` values |

```python
def terrain_heights(env):
    model, data = env.sim.model.ptr, env.sim.data.ptr  # the MuJoCo MjModel and MjData
    ...
    return heights
```

- The entries follow the default ones in the order of the list, so the indices of the default entries
  do not change.
- Route them to a network with `net_indexing_info`
  (see [Network Index Handler](04_network-index-handler.md)). An entry that no network lists is computed
  but not used. Without `net_indexing_info` every network reads the full observation.
- The function runs once per control step in every environment.

**What fits:** anything a function can compute from the simulation as a flat vector, such as ray casts,
a height map, contact forces or extra joint sensors. The actors and critics are fully connected
networks. A camera image therefore has to be reduced to a flat vector by your function; there is no
convolutional encoder.

## Reward terms

List them in `env_params.extra_rewards`:

```json
"extra_rewards": [
    {"name": "pelvis_tilt_rate_penalty", "weight": 0.01, "function": "my_package.rewards:tilt_rate"}
]
```

The function takes the environment and returns one number. Weight times value is added to the reward, and
the term appears under its name in the training log. `reward_curriculum` can schedule it like any other term.

An unknown key in `reward_keys_and_weights` stops the run at start-up. This catches misspelled terms.

## Environment classes

Subclass an environment to change more than observations and rewards, and register it in your module:

```python
# my_package/my_env.py
from gymnasium.envs.registration import register

from rl_train.envs.myoassist_leg_imitation_exo import MyoAssistLegImitationExo


class MyWalk(MyoAssistLegImitationExo): ...


register(id="MyWalk-v0", entry_point="my_package.my_env:MyWalk", max_episode_steps=1000)
```

Then set `"env_id": "my_package.my_env:MyWalk-v0"`. The part before the colon is the module to import.

Two class attributes tell the training code what it needs. A subclass inherits them:

| Attribute | Meaning |
|-----------|---------|
| `SESSION_CONFIG_TYPE` | Dataclass that the JSON config is read into |
| `DRIVES_DEVICE` | `True` if the policy also drives the device's actuators |

## Where Python looks for your module

Start the run with `python -m rl_train.run_train` from the repository root. Modules under the repository
root are then found by their dotted path. For a module elsewhere, install your package or add its folder to
`PYTHONPATH`. `run_policy_eval` and `run_seed_eval` need the same.

## Limits

- `ppo_params.mirror_coef` cannot be combined with `extra_observations`, because the mirror loss needs to
  know how each entry changes between left and right.
- The controller-optimization pipeline does not use these hooks.
