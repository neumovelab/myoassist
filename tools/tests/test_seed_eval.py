"""Multi-seed evaluation: episode quantities, the summary over seeds, and the joined training curve."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from myoassist_utils.eval_utils import REF_KEYS
from rl_train.analyzer.gait_data import GaitData
from rl_train.run_seed_eval import episode_metrics, median_seed, summarize, training_curve

STRIDE = 30


def _gait_data(muscles) -> GaitData:
    """Five strides of alternating stance (18 steps) and swing (12 steps) with constant activation."""
    n = 5 * STRIDE + 5
    stance = (np.arange(n) - 5) % STRIDE < 18
    stance[:5] = False
    data = GaitData()
    column = [[float(v)] for v in stance * 100.0]
    data.series_data["sensor_data"] = {f"{side}_{part}": {"data": column} for side in "rl" for part in ("foot", "toes")}
    data.series_data["actuator_data"] = {f"{m}_r": {"force": [[0.0]] * n, "act": [[0.5]] * n} for m in muscles}
    hip = [[float(v)] for v in np.cos(2 * np.pi * (np.arange(n) - 5) / STRIDE)]
    data.series_data["joint_data"] = {
        "pelvis_tx": {"qpos": [[0.0]] * n, "qvel": [[1.0]] * n},
        "hip_flexion_r": {"qpos": hip, "qvel": [[0.0]] * n},
    }
    data.metadata["data_length"] = n
    return data


def _episode(fell=False):
    data = _gait_data(["soleus", "fdl"])
    n = data.metadata["data_length"]
    data.metadata.update(fell=fell, total_reward=3.0)
    data.metadata["actuator_info"] = {
        "soleus_r": {"transmission": "tendon", "ctrlrange": [0.0, 1.0], "muscle": True, "side": "r"},
        "fdl_r": {"transmission": "tendon", "ctrlrange": [0.0, 1.0], "muscle": True, "side": "r"},
        "Exo_R": {"transmission": "joint", "ctrlrange": [-1.0, 0.0], "muscle": False, "side": "r"},
    }
    torque = -20.0 * np.sin(np.pi * ((np.arange(n) - 5) % STRIDE) / STRIDE)
    data.series_data["actuator_data"]["Exo_R"] = {"force": [[float(v)] for v in torque]}
    for joint in ("knee_angle_r", "ankle_angle_r"):
        data.series_data["joint_data"][joint] = {"qpos": [[0.1]] * n}
    data.series_data["target_data"] = {"target_velocity": [[1.2]] * n}
    return data


def test_episode_metrics_on_known_signals():
    reference = {key: np.zeros(100) for key in REF_KEYS.values()}
    metrics, strides = episode_metrics(_episode(), reference, fs=30.0)
    assert metrics["completed"] == 1 and metrics["total_reward"] == 3.0
    assert metrics["speed_rmse_m_s"] == pytest.approx(0.2)  # 1.0 m/s against a target of 1.2 m/s
    assert metrics["knee_rmse_deg"] == pytest.approx(np.rad2deg(0.1))
    assert metrics["mean_activation"] == pytest.approx(0.5)
    assert metrics["peak_Exo_R_Nm"] == pytest.approx(20.0, rel=0.01)  # assistance is positive
    assert "emg_r_soleus" in metrics and "emg_r_fdl" not in metrics
    assert strides["Exo_R_Nm"].shape == (metrics["strides"], 101)


def test_episode_that_fell_is_not_completed():
    metrics, _ = episode_metrics(_episode(fell=True), {key: np.zeros(100) for key in REF_KEYS.values()}, fs=30.0)
    assert metrics["completed"] == 0


def test_summary_averages_episodes_first_and_seeds_second():
    rows = []
    for seed, returns in ((1, (10.0, 20.0)), (2, (40.0, 40.0)), (3, (0.0, 2.0))):
        for evaluation_seed, value in enumerate(returns):
            rows.append(
                dict(
                    training_seed=seed,
                    session=f"s{seed}",
                    checkpoint_steps=8,
                    evaluation_seed=evaluation_seed,
                    completed=evaluation_seed,
                    total_reward=value,
                    strides=evaluation_seed,
                    hip_rmse_deg=np.nan if evaluation_seed == 0 else 5.0,
                )
            )
    summary = summarize(pd.DataFrame(rows)).set_index("training_seed")
    assert summary["total_reward"].tolist() == pytest.approx([15.0, 40.0, 1.0, 56 / 3, np.std([15, 40, 1], ddof=1)])
    assert summary.loc[1, "episodes_completed"] == 1 and summary.loc[1, "episodes_with_strides"] == 1
    assert summary.loc[1, "hip_rmse_deg"] == 5.0  # the episode without strides does not count
    assert median_seed(summary.reset_index()) == 1


def test_training_curve_joins_the_session_it_continued_from(tmp_path):
    def session(name, steps, checkpoint):
        (tmp_path / name).mkdir()
        config = {"env_params": {"seed": 7, "prev_trained_policy_path": checkpoint}}
        (tmp_path / name / "session_config.json").write_text(json.dumps(config))
        log = [{"num_timesteps": n, "average_reward_per_episode": float(n)} for n in steps]
        (tmp_path / name / "train_log.json").write_text(json.dumps({"log_datas": log}))

    session("first", [100, 200, 300], None)
    session("second", [250, 350], "results\\first\\trained_models\\model_200")
    curve = training_curve(tmp_path / "second")
    assert curve["steps"].tolist() == [100, 200, 250, 350]
    assert curve["session"].tolist() == ["first", "first", "second", "second"]
