"""Provenance of a CO run: the CMA-ES seed, the code, the packages, and the machine.

train.py writes it to ``run_info.json`` in the results folder when the run starts and adds the end
time and the wall-clock time when it finishes, so each result names the commit and the seed that
produced it.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Dict, Optional

from ctrl_optim.ctrl.param_layout import REFLEX_GAIN_SET

RUN_INFO = "run_info.json"
PACKAGES = ("MyoAssist", "assist-sim", "myo-sim", "myoassist-terrains", "MyoSuite", "mujoco", "cma", "numpy")


def check_cma_seed(seed: Optional[int]) -> int:
    """The CMA-ES seed: a positive integer. pycma reads 0 and None as "seed from the clock"."""
    if seed is None or int(seed) <= 0:
        raise ValueError(f"--seed must be a positive integer (pycma reads 0 as the clock), got {seed!r}")
    return int(seed)


def _git(repo_root: str, *args: str) -> Optional[str]:
    try:
        # rstrip only: a status line starts with a space when the change is not staged
        return subprocess.check_output(["git", "-C", repo_root, *args], stderr=subprocess.DEVNULL, text=True).rstrip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _version(package: str) -> Optional[str]:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def collect_run_info(seed: int, repo_root: str, threads: Optional[int] = None) -> Dict[str, Any]:
    """Seed, command, git commit and modified tracked files, package versions, and machine."""
    modified = _git(repo_root, "status", "--porcelain", "--untracked-files=no")
    return {
        "cma_seed": seed,
        "reflex_gain_set": REFLEX_GAIN_SET,
        "command": [os.path.basename(sys.executable), *sys.argv],
        "git_commit": _git(repo_root, "rev-parse", "HEAD"),
        "git_modified": None if modified is None else [line for line in modified.splitlines() if line],
        "packages": {p: _version(p) for p in PACKAGES},
        "python": platform.python_version(),
        "host": platform.node(),
        "os": platform.platform(),
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "threads": threads,
        "started": datetime.now().isoformat(timespec="seconds"),
    }


def write_run_info(save_path: str, info: Dict[str, Any]) -> str:
    path = os.path.join(save_path, RUN_INFO)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return path


def finish_run_info(save_path: str, info: Dict[str, Any], **results: Any) -> str:
    """Add the end time, the wall-clock time (s) and the given results, and rewrite the file."""
    end = datetime.now()
    info = {**info, **results, "finished": end.isoformat(timespec="seconds")}
    info["wall_clock_s"] = round((end - datetime.fromisoformat(info["started"])).total_seconds(), 1)
    return write_run_info(save_path, info)
