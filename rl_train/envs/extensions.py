"""Observation entries and reward terms that a config adds by naming Python functions.

A config lists them in `env_params.extra_observations` and `env_params.extra_rewards`, each with the
function as "module:function". The functions take the environment (a `MyoAssistLegBase`) and read its
state, for example `env.sim.model` and `env.sim.data`, so a new sensor or objective needs no change to
the environment classes. The guide is docs/reinforcement-learning/07_extension-hooks.md.
"""

from __future__ import annotations

import dataclasses
import importlib
from typing import Callable

import numpy as np


def load_function(path: str) -> Callable:
    module, separator, name = path.partition(":")
    assert separator and name, f"write the function as 'module:function', got {path!r}"
    function = getattr(importlib.import_module(module), name)
    assert callable(function), f"{path!r} is not a function"
    return function


@dataclasses.dataclass(frozen=True)
class ExtraObservation:
    name: str
    size: int
    function: Callable

    def __call__(self, env) -> np.ndarray:
        value = np.asarray(self.function(env), dtype=float)
        assert value.shape == (self.size,), f"observation {self.name!r} has size {self.size}, its function gave {value.shape}"
        return value


@dataclasses.dataclass(frozen=True)
class ExtraReward:
    name: str
    weight: float
    function: Callable

    def __call__(self, env) -> float:
        return float(self.function(env))


def load_extensions(kind: type, entries: list[dict], taken_names) -> list:
    """Build every entry of a config list as `kind`, refusing missing or unknown fields and used names."""
    fields = {field.name for field in dataclasses.fields(kind)}
    names = set(taken_names)
    extensions = []
    for entry in entries:
        assert set(entry) == fields, f"{kind.__name__} takes exactly the fields {sorted(fields)}, got {sorted(entry)}"
        assert entry["name"] not in names, f"the name {entry['name']!r} is already used; taken are {sorted(names)}"
        names.add(entry["name"])
        extensions.append(kind(**{**entry, "function": load_function(entry["function"])}))
    return extensions
