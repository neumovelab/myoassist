"""Reference EMG: the CSV, its mapping to the model's muscles, its timing and its overlay on the reports."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from myoassist_utils.eval_utils import draw_muscle_grid
from myoassist_utils.reference_emg import (
    EMG_GROUPS,
    MUSCLE_TO_EMG_GROUP,
    MUSCLES_WITHOUT_EMG,
    load_reference_emg,
    reference_emg_curve,
)
from rl_train.analyzer.gait_data import GaitData

STRIDE = 30


def test_every_muscle_of_the_models_is_mapped_or_listed_as_unmapped():
    import mujoco

    from myoassist_utils.compose import compose_env_model

    for msk in ("myolegs22", "myolegs26"):
        model = mujoco.MjModel.from_xml_string(compose_env_model(msk, "Tutorial_L1", terrain=None))
        muscles = {
            model.actuator(i).name[:-2] for i in range(model.nu) if model.actuator_dyntype[i] == mujoco.mjtDyn.mjDYN_MUSCLE
        }
        assert muscles <= set(MUSCLE_TO_EMG_GROUP) | set(MUSCLES_WITHOUT_EMG)
    assert set(MUSCLE_TO_EMG_GROUP.values()) == set(EMG_GROUPS)


def test_curve_starts_and_ends_at_heel_strike():
    emg = load_reference_emg()
    for muscle, group in MUSCLE_TO_EMG_GROUP.items():
        curve = reference_emg_curve(muscle)
        column = emg[:, EMG_GROUPS.index(group)]
        np.testing.assert_allclose(curve[:100], column)
        assert curve[100] == column[0]
    # Timing that only holds if the cycle starts at heel strike.
    assert 35 <= reference_emg_curve("soleus").argmax() <= 50
    assert reference_emg_curve("tibant")[[0, 100]].min() > 0.3
    assert reference_emg_curve("hamstrings").argmax() > 80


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


@pytest.mark.parametrize("overlay", [True, False])
def test_overlay_can_be_switched_off(overlay):
    fig, axes = plt.subplots(1, 2)
    draw_muscle_grid(axes, _gait_data(["fdl", "soleus"]), n_cols=2, reference_emg=overlay)
    fdl, soleus = axes
    curves = [line for line in soleus.lines if "reference EMG" in str(line.get_label())]
    assert len(curves) == overlay
    if overlay:
        np.testing.assert_array_equal(curves[0].get_ydata(), reference_emg_curve("soleus"))
    assert [t.get_text() for t in fdl.texts] == (["no reference EMG"] if overlay else [])
    plt.close(fig)
