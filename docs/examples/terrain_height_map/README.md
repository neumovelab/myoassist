# Tutorial: a terrain height map as an observation

This folder adds two things to the walking example without editing MyoAssist:

- an observation, `terrain_heights`: the ground height at 15 points ahead of the pelvis, from
  MuJoCo ray casts
- a reward term, `pelvis_tilt_rate_penalty`

| File | Content |
|------|---------|
| `height_map.py` | The two functions. Each takes the environment and reads its state. |
| `config.json` | The walking tutorial config plus `extra_observations`, `extra_rewards` and the terrain. |
| `terrain.json` | A tiled course: flat, slope, stairs. |

Run it from the repository root. Use `-m`, so that Python finds `docs.examples...`:

```bash
python -m rl_train.run_train --config_file_path docs/examples/terrain_height_map/config.json
```

The run takes 8,192 steps. That shows the setup works; it is far too short to learn to walk.

## What the config adds

```json
"extra_observations": [
    {"name": "terrain_heights", "size": 15,
     "function": "docs.examples.terrain_height_map.height_map:terrain_heights"}
],
"extra_rewards": [
    {"name": "pelvis_tilt_rate_penalty", "weight": 0.01,
     "function": "docs.examples.terrain_height_map.height_map:pelvis_tilt_rate_penalty"}
]
```

The default observation has 44 entries, so the heights are entries 44 to 58. In `net_indexing_info`
the human actor and the critic read them with `{"type": "range", "range": [44, 59]}`. The exo actor has
no such line, so it does not see them.

To make your own, copy the folder, change the functions, and point the config at your module. The full
description is in [Extension Hooks](../../reinforcement-learning/07_extension-hooks.md).
