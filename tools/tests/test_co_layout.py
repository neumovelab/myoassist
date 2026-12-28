"""CO parameter-layout smoke tests (the sim-free half of co-smoke).

These assert that the single source of truth (:class:`ParamLayout`) and the bounds
generator agree on the flat CMA-ES vector across every control mode and device
tail. The point mirrors the RL observation-layout assertion: configs and bounds
address the vector by absolute block offset, so a count drift silently repoints
the reflex / pose / tail blocks -- the old "D6" defect, where a length mismatch
became ``np.ones(N)`` instead of an error. Pure counts, milliseconds, no sim.
"""

from __future__ import annotations

import numpy as np
import pytest

from ctrl_optim.ctrl.param_layout import DEFAULT_START_2D, ParamLayout, default_start
from ctrl_optim.optim.optim_utils.bounds import get_bounds


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        (dict(control_mode="2D"), 77),
        (dict(control_mode="3D"), 97),
        (dict(control_mode="2D", bilateral=True), 128),
        (dict(control_mode="3D", bilateral=True), 160),
        (dict(control_mode="2D", bilateral=True, stiffness=2), 130),  # amp + K-Foot stiffness
        (dict(control_mode="2D", spline=4), 81),  # exo 4-param spline
        (dict(control_mode="3D", spline=12), 109),  # exo 6-point spline (2n)
        (dict(control_mode="2D", bilateral=True, impedance=12), 140),  # amp + powered ankle
        (dict(control_mode="2D", bilateral=True, impedance=24), 152),  # amp + powered knee and ankle
        (dict(control_mode="3D", bilateral=True, impedance=24), 184),
    ],
)
def test_paramlayout_total(kwargs, expected):
    assert ParamLayout(**kwargs).total == expected


@pytest.mark.parametrize(
    "musc,mode,kw,expected",
    [
        ("22", "2D", dict(bilateral=False, exo_spline=0, stiffness=0), 77),
        ("26", "3D", dict(bilateral=False, exo_spline=0, stiffness=0), 97),
        ("80", "3D", dict(bilateral=False, exo_spline=0, stiffness=0), 97),
        ("22", "2D", dict(bilateral=True, exo_spline=0, stiffness=0), 128),
        ("26", "3D", dict(bilateral=True, exo_spline=0, stiffness=0), 160),
        ("22", "2D", dict(bilateral=True, exo_spline=0, stiffness=2), 130),  # amp + K-Foot stiffness
        ("22", "2D", dict(bilateral=False, exo_spline=4, stiffness=0), 81),  # exo 4-param
        ("22", "2D", dict(bilateral=True, exo_spline=0, stiffness=0, impedance=12), 140),  # amp + powered ankle
        ("22", "2D", dict(bilateral=True, exo_spline=0, stiffness=0, impedance=24), 152),  # amp + powered knee and ankle
    ],
)
def test_get_bounds_length_matches_layout(musc, mode, kw, expected):
    """The bounds generator asserts len == layout.total internally; this also pins the numbers."""
    start, end = get_bounds(musc, mode, **kw)
    assert len(start) == len(end) == expected


def test_get_bounds_rejects_2d_only_model_in_3d():
    """The 22-muscle model has no hip ab/adductors, so 3D control must be refused."""
    with pytest.raises(ValueError):
        get_bounds("22", "3D", bilateral=False, exo_spline=0, stiffness=0)


def test_slices_partition_the_vector():
    """reflex | pose | spline | stiffness | impedance must tile [0, total) with no gap or overlap."""
    lay = ParamLayout("3D", bilateral=True, spline=4, stiffness=2, impedance=24)
    covered = []
    for s in (lay.slice_reflex(), lay.slice_pose(), lay.slice_spline(), lay.slice_stiffness(), lay.slice_impedance()):
        covered.extend(range(s.start, s.stop))
    assert covered == list(range(lay.total))


def test_impedance_tail_is_normalized():
    """The impedance tail is bounded to [0, 1], like the other device tails."""
    start, end = get_bounds("22", "2D", bilateral=True, exo_spline=0, stiffness=0, impedance=24)
    assert start[-24:] == [0.0] * 24 and end[-24:] == [1.0] * 24


def test_impedance_count_from_the_composed_model():
    """train.py sizes the tail from the model: 12 per powered joint."""
    from ctrl_optim.ctrl.prosthetic.impedance_ctrl import n_params_for_env

    assert n_params_for_env("myolegs22", "OpenSourceLeg_A_L1") == 12
    assert n_params_for_env("myolegs22", "NEUankle_L1") == 12
    assert n_params_for_env("myolegs22", "OpenSourceLeg_KA_L1") == 24


def test_default_start_fills_the_reflex_and_pose_blocks():
    values = np.loadtxt(DEFAULT_START_2D)
    uni = default_start("2D")
    np.testing.assert_array_equal(uni, values)
    bil = default_start("2D", bilateral=True)
    lay = ParamLayout("2D", bilateral=True)
    assert bil.shape == (lay.base,)
    for leg in ("r_leg", "l_leg"):
        np.testing.assert_array_equal(bil[lay.slice_reflex_leg(leg)], values[:51])
    np.testing.assert_array_equal(bil[lay.slice_pose()], values[51:])
    # 3D has no walking start: the hand-tuned ones.
    np.testing.assert_array_equal(default_start("3D"), np.ones(ParamLayout("3D").base))


def test_default_start_mirrors_the_pose_for_walk_right():
    left, right = default_start("2D")[51:], default_start("2D", init_pose="walk_right")[51:]
    assert right[0] == left[0] and right[7] == left[7]  # pelvis tilt and velocity
    assert (right[1], right[2], right[5], right[6]) == (left[2], left[1], left[6], left[5])  # hip, ankle r <-> l
    np.testing.assert_array_equal(right[8:17], left[17:26])  # activations r <-> l
    np.testing.assert_array_equal(default_start("2D", init_pose="stand")[51:], np.ones(26))
