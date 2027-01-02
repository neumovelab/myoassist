"""CO build-and-step smoke: compose + reflex_interface + planar_root, end to end.

For each representative (model, device, mode, reflex_mode) case, build the reflex
env with the canonical ``np.ones`` x0 (what ``train.py`` seeds CMA-ES with; in 2D the nominal
values of reflex gain set 2, see the last tests), reset,
and confirm the initial pose is valid -- the ``check_pose_validity`` gate that
``walk_cost`` turns into the ``1.2e6`` sim-error sentinel -- then step the reflex
controller and confirm ``qpos`` stays finite. There is no learning-quality
assertion: ``np.ones`` is the unoptimised start, so the model only has to compose,
seat with foot contact, and step -- not walk.

Coverage: the 26/3D case exercises the CO-only ``planar_root`` re-orientation; amp
exercises the bilateral + prosthetic K-Foot layout; ``+stiffness`` and
``ankle_range`` exercise those feature tails; ``myoLeg_reflex`` itself asserts
``len(params) == layout.total`` on construction, so each case also checks the
param contract for its mode.

The ``+impedance`` cases run the powered prostheses (OpenSourceLeg_A, OpenSourceLeg_KA,
NEUankle) under the four-phase impedance controller, in 2D on myolegs22 and in 3D on
myolegs26. Their impedance tail starts at the initDefaults gains, as ``train.py`` seeds it.
The test also checks that the controller, not the 0.01 reflex default, sets the prosthetic
actuator controls, and that the actuators produce torque.

The 80-muscle ``myolegs`` 3D case also guards the runtime seat
(``adjust_model_height``): the reflex env is always planar-root, so its vertical DOF
is ``pelvis_ty``, not ``qpos[2]`` (the freejoint z on the RL build). Seating the wrong
axis in 3D used to leave the 80-muscle feet ~7 cm off the ground with all foot GRF 0.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ctrl_optim.ctrl.reflex.reflex_interface import myoLeg_reflex
from ctrl_optim.optim.cost_functions.evaluate_cost import EFFORT_GROUPS, evaluateCost
from ctrl_optim.ctrl.param_layout import RETUNED_GAINS_2D
from myoassist_utils.reference_emg import load_reference_emg

REF_DIR = Path(__file__).resolve().parents[2] / "ctrl_optim" / "optim" / "ref_data"


def _build(
    mode,
    msk,
    device,
    leg,
    n,
    reflex_mode=None,
    optimize_stiffness=False,
    ankle_range=None,
    ankle_range_side="r",
    optimize_impedance=False,
):
    return myoLeg_reflex(
        sim_time=5,
        control_params=np.ones(n),
        mode=mode,
        init_pose="walk_left",
        delayed=False,
        slope_deg=0,
        msk_key=msk,
        device_key=device,
        leg_model=leg,
        reflex_mode=reflex_mode,
        optimize_stiffness=optimize_stiffness,
        ankle_range=ankle_range,
        ankle_range_side=ankle_range_side,
        optimize_impedance=optimize_impedance,
        exo_bool=False,
    )


CASES = [
    pytest.param(dict(mode="2D", msk="myolegs22", device="Tutorial_L1", leg="22", n=77), id="22-2D"),
    pytest.param(dict(mode="3D", msk="myolegs26", device="Tutorial_L1", leg="26", n=97), id="26-3D-planar_root"),
    pytest.param(
        dict(mode="2D", msk="myolegs22", device="KFoot_L1", leg="22", n=128, reflex_mode="amp"),
        id="amp-KFoot",
    ),
    pytest.param(
        dict(mode="2D", msk="myolegs22", device="KFoot_L1", leg="22", n=130, reflex_mode="amp", optimize_stiffness=True),
        id="amp-KFoot-stiffness",
    ),
    pytest.param(
        dict(mode="2D", msk="myolegs22", device="Anatomics_L1", leg="22", n=77, ankle_range=[-0.1745, 0.2618]),
        id="ROM-Anatomics",
    ),
    pytest.param(dict(mode="3D", msk="myolegs", device="Tutorial_L1", leg="80", n=97), id="80-3D"),
    pytest.param(
        dict(
            mode="2D", msk="myolegs22", device="OpenSourceLeg_A_L1", leg="22", n=140, reflex_mode="amp", optimize_impedance=True
        ),
        id="amp-OSL_A-impedance",
    ),
    pytest.param(
        dict(
            mode="2D",
            msk="myolegs22",
            device="OpenSourceLeg_KA_L1",
            leg="22",
            n=152,
            reflex_mode="amp",
            optimize_impedance=True,
        ),
        id="amp-OSL_KA-impedance",
    ),
    pytest.param(
        dict(mode="2D", msk="myolegs22", device="NEUankle_L1", leg="22", n=140, reflex_mode="amp", optimize_impedance=True),
        id="amp-NEUankle-impedance",
    ),
    pytest.param(
        dict(
            mode="3D",
            msk="myolegs26",
            device="OpenSourceLeg_KA_L1",
            leg="26",
            n=184,
            reflex_mode="amp",
            optimize_impedance=True,
        ),
        id="26-3D-amp-OSL_KA-impedance",
    ),
]


@pytest.mark.parametrize("case", CASES)
def test_reflex_env_builds_and_steps(case):
    env = _build(**case)  # myoLeg_reflex validates len(params) == layout.total on construction
    params = np.ones(case["n"])
    if env.ProsCtrl is not None:
        assert env.layout.impedance == env.ProsCtrl.n_params == 12 * len(env.ProsCtrl.joints)
        params[env.layout.slice_impedance()] = env.ProsCtrl.default_params()
    env.reset(params)
    assert env.check_pose_validity(), "initial pose invalid (would be the 1.2e6 sim-error)"
    steps = 0
    store = []
    pros_force = []
    for i in range(int(5 / env.dt)):
        cost_dict, sim_time, is_done = env.run_reflex_step_Cost()
        store.append({"obj_func_out": cost_dict.copy(), "sim_time": sim_time})
        if env.ProsCtrl is not None:
            data = env.env.sim.data
            for joint in env.ProsCtrl.joints:  # the last substep's control is the controller's torque law
                tau = env.ProsCtrl.last_torque[joint.name]
                assert data.ctrl[joint.actuator_id] == pytest.approx(joint.sign * tau / joint.gain)
            pros_force.append([abs(data.actuator_force[j.actuator_id]) for j in env.ProsCtrl.joints])
        steps = i + 1
        if is_done:
            break
    assert steps >= 1
    assert np.all(np.isfinite(np.asarray(env.env.sim.data.qpos))), "non-finite qpos after stepping"
    if env.ProsCtrl is not None:
        peak = np.max(pros_force, axis=0)
        assert np.all(peak > 1.0), f"prosthetic actuators produced no torque: peak |force| {peak} Nm"

    # The cost evaluation unpacks every frame of the rollout (in 3D also the hip adduction
    # and rotation and the pelvis list and rotation) before it checks the strides. A time
    # limit equal to the rollout length makes it unpack even a rollout that fell.
    one_step = np.genfromtxt(REF_DIR / "ref_kinematics_radians.csv", delimiter=",")
    one_emg = load_reference_emg()
    cost = evaluateCost(
        store, env.dt, env.mode, len(store), 0, env.muscles_dict, "Kine", one_step, one_emg, "ref_diff", 1.25, 5, 0.1, 1.5
    )
    assert np.isfinite(cost)

    # Every effort group is a group of the controller (a name mismatch silently drops it).
    # On a prosthetic side, groups can be empty or absent, so check the intact left leg.
    missing = set(EFFORT_GROUPS[env.mode]) - set(env.muscles_dict["l_leg"])
    assert not missing, f"effort groups not in muscles_dict: {missing}"


def test_rom_clamp_holds_the_selected_side():
    """--ankle_range clamps the ankle(s) of --ankle_range_side: the right one by default.

    It is a study constraint and needs no device. Before, it always clamped both
    ankles, so a unilateral device such as Anatomics_L1 also held the free ankle.
    """
    rom = [-0.1745, 0.2618]
    env = _build(mode="2D", msk="myolegs22", device="Anatomics_L1", leg="22", n=77, ankle_range=rom)
    assert env._rom_ankle_joints() == ("ankle_angle_r",)
    env = _build(mode="2D", msk="myolegs22", device="HMEDI_L1", leg="22", n=77, ankle_range=rom, ankle_range_side="both")
    assert env._rom_ankle_joints() == ("ankle_angle_r", "ankle_angle_l")


def test_rom_clamp_rejects_an_unknown_side():
    with pytest.raises(ValueError, match="ankle_range_side"):
        _build(mode="2D", msk="myolegs22", device="Anatomics_L1", leg="22", n=77, ankle_range=[-0.1, 0.1], ankle_range_side="x")


def test_anatomics_config_replays_with_its_rom_side():
    """The eval replays a run with the ROM side of its training config."""
    from ctrl_optim.optim.optim_utils.config_parser import parse_bat_config

    for ext in ("bat", "sh"):
        cfg = parse_bat_config(str(REF_DIR.parents[1] / "optim" / "training_configs" / f"anatomics_rom.{ext}"))
        assert cfg["ankle_range"] == [-0.1745, 0.2618]
        assert cfg["ankle_range_side"] == "r"


def _walk_env(params, gain_set, sim_time=5):
    env = myoLeg_reflex(
        sim_time=sim_time, control_params=params, mode="2D", init_pose="walk_left", delayed=False, slope_deg=0,
        msk_key="myolegs22", device_key="Tutorial_L1", leg_model="22", reflex_mode="uni", exo_bool=False,
        reflex_gain_set=gain_set,
    )  # fmt: skip
    env.reset(params)
    return env


def test_all_ones_walks_in_2d():
    # Gain set 2 retunes the 2D nominal values: the hand-tuned set 1 at ones falls at about 0.5 s
    # on the current 22-muscle model, so CMA-ES began in the early-termination stage.
    env = _walk_env(np.ones(77), 2)
    assert env.check_pose_validity()
    for _ in range(env.timestep_limit):
        _, t, done = env.run_reflex_step_Cost()
        assert not done, f"the 2D nominal values fell at {t:.2f} s"


def test_gain_set_2_at_ones_is_set_1_at_the_retuned_values():
    a, b = _walk_env(np.ones(77), 2, sim_time=1), _walk_env(np.loadtxt(RETUNED_GAINS_2D), 1, sim_time=1)
    for _ in range(a.timestep_limit):
        a.run_reflex_step_Cost()
        b.run_reflex_step_Cost()
    np.testing.assert_allclose(np.asarray(a.env.sim.data.qpos), np.asarray(b.env.sim.data.qpos), atol=1e-9)


# Devices whose DOFs equality constraints tie to the human (all others have none, so the reset
# projection leaves them as they were).
TIED_DEVICES = ["Hippo_L1", "STRIDE_L2", "UTAnkleExo_L2"]
POSE_JOINTS = ("pelvis_tx", "pelvis_ty", "pelvis_tilt", "hip_flexion_r", "hip_flexion_l", "knee_angle_r",
               "knee_angle_l", "ankle_angle_r", "ankle_angle_l")  # fmt: skip


def _reset_env(device, place=True, monkeypatch=None):
    if not place:
        monkeypatch.setattr(myoLeg_reflex, "_place_device", lambda self: None)
    env = myoLeg_reflex(
        sim_time=1, control_params=np.ones(77), mode="2D", init_pose="walk_left", delayed=False, slope_deg=0,
        msk_key="myolegs22", device_key=device, leg_model="22", exo_bool=False,
    )  # fmt: skip
    env.reset()
    if not place:
        monkeypatch.undo()
    return env


@pytest.mark.parametrize("device", TIED_DEVICES)
def test_reset_puts_the_device_on_its_equalities(device, monkeypatch):
    from ctrl_optim.ctrl import device_equalities as de

    env = _reset_env(device)
    model, data = env.env.sim.model.ptr, env.env.sim.data.ptr
    eq_ids = de.device_equalities(model)
    assert len(eq_ids) and len(de.device_dofs(model))
    residual, jacobian = de._residual_and_jacobian(model, data, eq_ids)
    assert np.max(np.abs(residual)) < de.MAX_RESIDUAL
    assert np.max(np.abs(jacobian @ data.qvel)) < 1e-9, "the device velocity is not on the constraint tangent"
    # Before the projection the device started millimetres off (UT 57 mm at ones).
    unplaced = _reset_env(device, place=False, monkeypatch=monkeypatch)
    r0, _ = de._residual_and_jacobian(unplaced.env.sim.model.ptr, unplaced.env.sim.data.ptr, eq_ids)
    assert np.max(np.abs(r0)) > 1e-3
    # The human pose is the reset's: the projection moves device DOFs only.
    for name in POSE_JOINTS:
        assert data.joint(name).qpos[0] == unplaced.env.sim.data.ptr.joint(name).qpos[0], name


def test_reset_projection_is_a_no_op_without_device_equalities():
    from ctrl_optim.ctrl import device_equalities as de

    env = _reset_env("Tutorial_L1")
    model, data = env.env.sim.model.ptr, env.env.sim.data.ptr
    assert len(de.device_equalities(model)) == 0
    qpos, qvel = data.qpos.copy(), data.qvel.copy()
    assert de.place_device_on_equalities(model, data) == 0.0
    np.testing.assert_array_equal(data.qpos, qpos)
    np.testing.assert_array_equal(data.qvel, qvel)


def test_floor_check_skips_only_bodies_that_cannot_touch_the_floor():
    # UTAnkleExo_L2's foot part has its frame origin on its lower edge, below the sole, and is
    # excluded from contact with the world; checking it made every UT pose invalid (1.2e6).
    env = _reset_env("UTAnkleExo_L2")
    model = env.env.sim.model.ptr
    if not any(int(sig) >> 16 == 0 for sig in model.exclude_signature):
        pytest.skip("needs assist_sim 1.1.1 (UTAnkleExo_L2 foot part excluded from the floor)")
    skipped = sorted(set(range(2, model.nbody)) - set(env._floor_checked_bodies().tolist()))
    assert [model.body(b).name for b in skipped] == ["UTAnkleExo_L2_part3_dx", "UTAnkleExo_L2_part3_sx"]
    assert env.check_pose_validity()
    bare = _reset_env("Tutorial_L1")
    assert bare._floor_checked_bodies().tolist() == list(range(2, bare.env.sim.model.nbody))


def test_kine_musc_is_kine_plus_emg_tracking():
    from argparse import Namespace

    from ctrl_optim.optim.config.environment import get_optimization_suffix, get_optimization_type
    from ctrl_optim.optim.cost_functions.evaluate_cost import FINAL_TERMS

    flags = {k: False for k in ("effort", "effort_knee", "classic", "kinematics", "velocity", "velocity_grf",
                                "kinematics_grf", "kinematics_grf_musc", "vel_musc", "vel_musc_grf")}  # fmt: skip
    assert get_optimization_type(Namespace(**flags, kinematics_musc=True)) == "Kine_musc"
    assert get_optimization_suffix("Kine_musc") == "Kine_musc"
    assert FINAL_TERMS["Kine_musc"] == FINAL_TERMS["Kine"] + ("emg",)

    env = _walk_env(np.ones(77), 2, sim_time=10)
    store = []
    for _ in range(env.timestep_limit):
        cost_dict, sim_time, done = env.run_reflex_step_Cost()
        store.append({"obj_func_out": cost_dict.copy(), "sim_time": sim_time})
        assert not done
    one_step = np.genfromtxt(REF_DIR / "ref_kinematics_radians.csv", delimiter=",")
    args = (store, env.dt, env.mode, env.timestep_limit, 0, env.muscles_dict)
    rest = (one_step, load_reference_emg(), "ref_diff", 1.25, 5, 0.125, 1.5)
    kine = evaluateCost(*args, "Kine", *rest, eval_mode=True)
    musc = evaluateCost(*args, "Kine_musc", *rest, eval_mode=True)
    assert musc["EMG_Cost"] > 0
    assert musc["Final_Cost"] == pytest.approx(kine["Final_Cost"] + musc["EMG_Cost"])
