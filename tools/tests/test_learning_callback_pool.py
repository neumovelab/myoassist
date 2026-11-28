"""Regression test for Issue #36: analyzer Pool must use the ``spawn`` start method.

On Linux, ``multiprocessing.Pool()`` defaults to ``fork``, which inherits an already-initialized
CUDA context from the parent training process and crashes the child with
``RuntimeError: Cannot re-initialize CUDA in forked subprocess``.
"""

from __future__ import annotations

import importlib
import multiprocessing
import pickle
import sys
import types
from types import SimpleNamespace

import pytest


@pytest.fixture()
def learning_callback_module(monkeypatch):
    """Import ``rl_train.utils.learning_callback``, stubbing heavy RL/sim deps only if absent."""
    try:
        yield importlib.import_module("rl_train.utils.learning_callback")
        return
    except ModuleNotFoundError:
        pass

    sb3_mod = types.ModuleType("stable_baselines3")
    sb3_common = types.ModuleType("stable_baselines3.common")
    sb3_callbacks = types.ModuleType("stable_baselines3.common.callbacks")

    class _StubBaseCallback:
        def __init__(self, verbose: int = 0):
            self.verbose = verbose
            self.num_timesteps = 0

        def _on_rollout_end(self) -> None:
            pass

    sb3_callbacks.BaseCallback = _StubBaseCallback
    sb3_common.callbacks = sb3_callbacks
    sb3_mod.common = sb3_common

    analyzer_mod = types.ModuleType("rl_train.analyzer.train_analyzer")
    analyzer_mod.TrainAnalyzer = type("TrainAnalyzer", (), {})
    envs_mod = types.ModuleType("rl_train.envs")

    for name, mod in (
        ("stable_baselines3", sb3_mod),
        ("stable_baselines3.common", sb3_common),
        ("stable_baselines3.common.callbacks", sb3_callbacks),
        ("rl_train.envs", envs_mod),
        ("rl_train.analyzer.train_analyzer", analyzer_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.delitem(sys.modules, "rl_train.utils.learning_callback", raising=False)
    mod = importlib.import_module("rl_train.utils.learning_callback")
    try:
        yield mod
    finally:
        sys.modules.pop("rl_train.utils.learning_callback", None)


def test_rollout_end_uses_spawn_context_for_analyzer_pool(learning_callback_module, monkeypatch, tmp_path):
    """_on_rollout_end must create the analyzer Pool from multiprocessing.get_context('spawn')."""
    requested_methods: list[str | None] = []
    pool_calls: list[dict] = []

    class _FakePool:
        def __init__(self, processes=None):
            self.processes = processes
            self.applied = []
            self.closed = False
            self.joined = False
            pool_calls.append({"processes": processes, "pool": self})

        def apply(self, func, args=()):
            self.applied.append((func, args))

        def close(self):
            self.closed = True

        def join(self):
            self.joined = True

    def _fail_default_pool(*args, **kwargs):
        pytest.fail("Called default multiprocessing.Pool instead of multiprocessing.get_context('spawn').Pool")

    real_get_context = multiprocessing.get_context

    def _spy_get_context(method=None):
        requested_methods.append(method)
        ctx = real_get_context(method)
        monkeypatch.setattr(ctx, "Pool", _FakePool)
        return ctx

    monkeypatch.setattr(multiprocessing, "Pool", _fail_default_pool)
    monkeypatch.setattr(learning_callback_module, "Pool", _fail_default_pool, raising=False)
    monkeypatch.setattr(multiprocessing, "get_context", _spy_get_context)

    log_handler = SimpleNamespace(log_dir=str(tmp_path))
    callback = learning_callback_module.BaseCustomLearningCallback(
        log_rollout_freq=3,
        evaluate_freq=2,
        log_handler=log_handler,
    )
    callback.log_count = 2
    callback._on_rollout_end(write_log=False)

    assert requested_methods == ["spawn"], (
        f"Expected analyzer Pool to use multiprocessing.get_context('spawn'), got {requested_methods!r}"
    )
    assert len(pool_calls) == 1
    assert pool_calls[0]["processes"] == 1
    fake_pool = pool_calls[0]["pool"]
    assert fake_pool.applied == [(learning_callback_module._analyze_process, (str(tmp_path),))]
    assert fake_pool.closed is True
    assert fake_pool.joined is True


def test_analyze_process_is_picklable_for_spawn(learning_callback_module):
    """Spawned workers pickle the target function, so _analyze_process must remain top-level."""
    payload = pickle.dumps(learning_callback_module._analyze_process)
    assert pickle.loads(payload) is learning_callback_module._analyze_process
