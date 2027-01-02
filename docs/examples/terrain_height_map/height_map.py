"""A terrain height map as an extra observation, and an extra reward term, for config.json here.

Neither function is known to MyoAssist: the config names them, see README.md.
"""

from __future__ import annotations

import mujoco
import numpy as np

# The grid, in meters from the pelvis. The models walk along +x.
AHEAD = (0.2, 0.4, 0.6, 0.8, 1.0)
SIDEWAYS = (-0.1, 0.0, 0.1)
# Rays start this far above the pelvis, and ground deeper than this below it is reported at this depth.
RAY_START = 1.0
MAX_DEPTH = 2.0
DOWN = np.array([0.0, 0.0, -1.0])


def terrain_heights(env) -> np.ndarray:
    """Ground height relative to the pelvis at the 15 grid points, nearest row first."""
    model, data = env.sim.model.ptr, env.sim.data.ptr
    pelvis = data.body("pelvis").xpos
    heights = [_ground_height(model, data, pelvis + [x, y, RAY_START]) - pelvis[2] for x in AHEAD for y in SIDEWAYS]
    return np.maximum(heights, -MAX_DEPTH)


def _ground_height(model, data, point) -> float:
    """Height of the first fixed geom under `point`; the ray passes through the model's own body."""
    geom = np.zeros(1, dtype=np.int32)
    while True:
        distance = mujoco.mj_ray(model, data, point, DOWN, None, 1, -1, geom)
        if geom[0] < 0:
            return -np.inf
        point = point + distance * DOWN
        if model.body_weldid[model.geom_bodyid[geom[0]]] == 0:
            return point[2]
        point = point + 1e-4 * DOWN


def pelvis_tilt_rate_penalty(env) -> float:
    """Minus the squared pelvis tilt velocity; the config gives its weight."""
    return -float(env.sim.data.joint("pelvis_tilt").qvel[0] ** 2)
