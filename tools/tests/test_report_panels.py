"""Report panels (myoassist_utils.eval_utils): device actuators are found by type and side on every
device, every device keeps a panel, and the muscle panels carry the reference EMG.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from myoassist_utils import eval_utils  # noqa: E402
from myoassist_utils.reference_emg import reference_curve  # noqa: E402
from rl_train.analyzer.gait_data import GaitData, actuator_side, is_muscle  # noqa: E402

STRIDE = 50  # samples
STRIKES = range(50, 501, STRIDE)
LENGTH = 520


@pytest.mark.parametrize(
    "device,devices_r,n_muscles_r",
    [
        ("Tutorial_L1", ["Exo_R"], 11),
        ("UTAnkleExo_L2", ["UTAnkleExo_L2_part2part3act_dx"], 11),  # _dx = right
        ("STRIDE_L2", ["STRIDE_L2_cable_r"], 11),  # a cable, not a muscle
        ("OpenSourceLeg_A_L1", ["osl_ankle_torque_actuator"], 7),  # side from its joint
    ],
)
def test_right_device_actuators_by_type(device, devices_r, n_muscles_r):
    assist_sim = pytest.importorskip("assist_sim")
    model = assist_sim.load_combined("myolegs22", device)
    model = model[0] if isinstance(model, tuple) else model
    right = [i for i in range(model.nu) if actuator_side(model, i) == "r"]
    assert sorted(model.actuator(i).name for i in right if not is_muscle(model, i)) == devices_r
    assert sum(is_muscle(model, i) for i in right) == n_muscles_r


def _walk(series: dict, info: dict | None = None) -> GaitData:
    """Foot sensors with a right heel strike every STRIDE samples (as in test_gait_segmentation),
    and the given actuator series: name -> (key, values)."""
    heel, toes = np.zeros(LENGTH), np.zeros(LENGTH)
    for s in STRIKES:
        heel[s : s + 20] = 500.0
        toes[s + 5 : s + 32] = 500.0
    t = np.arange(LENGTH)
    gait = GaitData()
    gait.series_data["sensor_data"]["r_foot"] = {"data": [[v] for v in heel]}
    gait.series_data["sensor_data"]["r_toes"] = {"data": [[v] for v in toes]}
    hip = 0.5 * np.cos(2 * np.pi * (t - (STRIKES[0] - 6)) / STRIDE)
    gait.series_data["joint_data"]["hip_flexion_r"] = {"qpos": [[v] for v in hip]}
    gait.series_data["joint_data"]["pelvis_tx"] = {"qpos": [[0.0]] * LENGTH, "qvel": [[1.25]] * LENGTH}
    for name, (key, values) in series.items():
        gait.series_data["actuator_data"][name] = {key: [[float(v)] for v in values], "force": [[0.0]] * LENGTH}
    if info is not None:
        gait.metadata["actuator_info"] = info
    return gait


def _const(v):
    return ("act", np.full(LENGTH, v))


def test_data_without_flags_falls_back_to_names():
    gait = _walk({n: _const(0.1) for n in ("soleus_r", "fdl_r", "soleus_l", "Exo_R", "STRIDE_L2_cable_r")})
    assert eval_utils.right_actuators(gait) == (["fdl_r", "soleus_r"], ["Exo_R", "STRIDE_L2_cable_r"])


def test_recorded_flags_decide():
    names = ("soleus_r", "osl_ankle_torque_actuator", "UTAnkleExo_L2_part2part3act_dx", "UTAnkleExo_L2_part2part3act_sx")
    info = {
        "soleus_r": {"muscle": True, "side": "r"},
        "osl_ankle_torque_actuator": {"muscle": False, "side": "r"},
        "UTAnkleExo_L2_part2part3act_dx": {"muscle": False, "side": "r"},
        "UTAnkleExo_L2_part2part3act_sx": {"muscle": False, "side": "l"},
    }
    gait = _walk({n: _const(0.1) for n in names}, info)
    assert eval_utils.right_actuators(gait) == (
        ["soleus_r"],
        ["UTAnkleExo_L2_part2part3act_dx", "osl_ankle_torque_actuator"],
    )


def test_devices_keep_their_panels():
    muscles = [f"{m}_r" for m in eval_utils.MUSCLE_ORDER] + ["abd_r", "add_r"]  # 13 muscles
    gait = _walk({n: _const(0.1) for n in [*muscles, "Exo_R"]})
    names, devices = eval_utils.grid_actuators(gait, 12)
    assert len(names) == 12 and names[-1] == "Exo_R" and devices == ["Exo_R"]


def _phase_curve(group: str) -> np.ndarray:
    """The reference EMG of a group as a signal over time, in phase with the right heel strikes."""
    phase = ((np.arange(LENGTH) - STRIKES[0]) % STRIDE) / STRIDE * 100.0
    return np.interp(phase, np.linspace(0, 100, 101), reference_curve(group, "r", "r", n_points=101))


def test_metrics_and_overlay():
    gait = _walk({"soleus_r": ("act", _phase_curve("SOL")), "fdl_r": _const(0.95), "Exo_R": _const(0.0)})
    rows = {r["muscle"]: r for r in eval_utils.muscle_emg_metrics(gait)}
    assert rows["soleus"]["emg_group"] == "SOL" and rows["soleus"]["corr_with_reference_emg"] > 0.95
    assert rows["soleus"]["fraction_above_0.9"] == 0.0
    assert rows["fdl"]["corr_with_reference_emg"] is None and rows["fdl"]["fraction_above_0.9"] == 1.0

    fig, axes = plt.subplots(3, 4)
    line = eval_utils.draw_muscle_grid(axes.ravel(), gait)
    np.testing.assert_allclose(line.get_ydata(), reference_curve("SOL", "r", "r", n_points=101))
    texts = [t.get_text() for ax in axes.ravel() for t in ax.texts]
    assert texts.count("no reference EMG") == 1  # FDL
    assert [ax.get_title() for ax in axes.ravel()[:3]] == ["fdl", "soleus", "Exo (N·m)"]
    plt.close(fig)

    fig, axes = plt.subplots(3, 4)
    assert eval_utils.draw_muscle_grid(axes.ravel(), gait, emg_overlay=False) is None
    plt.close(fig)
