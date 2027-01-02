"""The shared reference EMG (myoassist_utils.reference_emg): file layout, muscle mapping, and phase."""

from __future__ import annotations

import numpy as np
import pytest

from myoassist_utils import reference_emg as remg


def test_file_layout():
    emg = remg.load_reference_emg()
    assert emg.shape == (100, len(remg.EMG_GROUPS))
    assert emg.min() >= 0.0 and emg.max() <= 1.0
    emg[0, 0] = 5.0  # a copy: callers cannot change the cached data
    assert remg.load_reference_emg()[0, 0] != 5.0


def test_rows_start_at_heel_strike():
    # Normal walking from heel strike: the plantarflexors peak in late stance, the tibialis
    # anterior is active at heel strike, and the hamstrings peak in late swing.
    peak = {g: int(np.argmax(remg.reference_curve(g, "r", "r"))) for g in ("GAS", "SOL", "TA", "HAM")}
    assert 30 <= peak["GAS"] <= 50 and 30 <= peak["SOL"] <= 50
    assert peak["TA"] >= 90 or peak["TA"] <= 10
    assert 80 <= peak["HAM"] <= 95


@pytest.mark.parametrize(
    "muscle,group",
    [
        ("iliopsoas_r", "HFL"),
        ("glutmax_l", "GLU"),
        ("hamstrings", "HAM"),
        ("rectfem_r", "RF"),
        ("vasti_r", "VAS"),
        ("bifemsh_r", "BFSH"),
        ("gastroc_r", "GAS"),
        ("soleus_r", "SOL"),
        ("tibant_r", "TA"),
        ("edl_r", None),
        ("fdl_r", None),
        ("gasmed_r", "GAS"),
        ("addlong_l", "HAD"),
    ],
)
def test_muscle_groups(muscle, group):
    assert remg.muscle_group(muscle) == group


def test_unknown_muscle_raises():
    with pytest.raises(KeyError):
        remg.muscle_group("Exo_R")


def test_phase_shift_and_resampling():
    assert remg.phase_shift("r_leg", "r") == 0
    assert remg.phase_shift("l", "r_leg") == 50
    with pytest.raises(ValueError):
        remg.phase_shift("x", "r")
    own = remg.reference_curve("SOL", "r", "r")
    other = remg.reference_curve("SOL", "l", "r")
    np.testing.assert_array_equal(other, np.roll(own, 50))
    on_grid = remg.reference_curve("SOL", "r", "r", n_points=101)  # 0 to 100% inclusive
    assert on_grid.shape == (101,)
    np.testing.assert_allclose(on_grid[[0, 50, 100]], [own[0], own[50], own[0]])
