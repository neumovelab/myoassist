"""Device-human attachment forces in GaitData (series_data["attachment_data"]).

Which equality constraints count as attachments (one device object, one human object), and a static
check: with the human held at the `stand` keyframe and the device unactuated, the vertical forces that
the human exerts on each UTAnkleExo_L2 leg through its three connects, plus any contact force on the
device, carry the weight of that device leg.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from rl_train.analyzer.gait_data import (
    ATTACHMENT_EQ_TYPES,
    GaitData,
    attachment_constraints,
    device_name_prefixes,
    is_device_name,
)

assist_sim = pytest.importorskip("assist_sim")

MSKS = ("myolegs22", "myolegs26", "myolegs", "myofullbody")
NAMED = (mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_SITE)


def _names(model) -> set[str]:
    sizes = {
        mujoco.mjtObj.mjOBJ_BODY: model.nbody,
        mujoco.mjtObj.mjOBJ_JOINT: model.njnt,
        mujoco.mjtObj.mjOBJ_SITE: model.nsite,
    }
    return {mujoco.mj_id2name(model, t, i) or "" for t in NAMED for i in range(sizes[t])}


@pytest.mark.parametrize("msk", MSKS)
def test_no_msk_name_is_a_device_name(msk):
    assert len(device_name_prefixes()) >= 13 and "UTAnkleExo_L2_" in device_name_prefixes()
    model, _ = assist_sim.load_msk(msk)
    assert not sorted(n for n in _names(model) if is_device_name(n))


@pytest.mark.parametrize("msk", ["myolegs22", "myolegs", "myofullbody"])  # myofullbody: spine names such as L1_L2_FE
def test_attachments_are_the_device_human_constraints(msk):
    human = _names(assist_sim.load_msk(msk)[0]) - {"", "world"}
    for device in assist_sim.get_available_combinations()[msk]:
        model = assist_sim.load_combined(msk, device)
        model = model[0] if isinstance(model, tuple) else model
        expected = set()
        for eq in range(model.neq):
            if int(model.eq_type[eq]) not in ATTACHMENT_EQ_TYPES:
                continue
            objtype = int(model.eq_objtype[eq])
            objs = [
                mujoco.mj_id2name(model, objtype, int(i)) if i >= 0 else None
                for i in (model.eq_obj1id[eq], model.eq_obj2id[eq])
            ]
            in_human = [o in human for o in objs]
            if None not in objs and "world" not in objs and in_human.count(True) == 1:
                expected.add(eq)
        found = attachment_constraints(model)
        assert {a["eq_id"] for a in found} == expected, device
        if device == "UTAnkleExo_L2":
            assert len(found) == 6 and {a["type"] for a in found} == {"connect"}
        if device == "STRIDE_L2":
            assert len(found) == 2 and {a["type"] for a in found} == {"joint"}  # shank link to the ankle


def _device_contact_z(m, d, side: str) -> float:
    """Vertical contact force (N, world) on the UT device bodies of one side."""
    total = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        f = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, f)
        fz = (c.frame.reshape(3, 3).T @ f[:3])[2]  # force on geom2
        for geom, sign in ((c.geom2, 1.0), (c.geom1, -1.0)):
            name = m.body(m.geom_bodyid[geom]).name
            if is_device_name(name) and name.endswith("_" + side):
                total += sign * fz
    return total


def test_attachments_read_through_the_dm_control_wrapper():
    from dm_control import mujoco as dm_mujoco

    from myoassist_utils.compose import compose_env_model

    physics = dm_mujoco.Physics.from_xml_string(compose_env_model("myolegs22", "UTAnkleExo_L2"))
    assert attachment_constraints(physics.model) == attachment_constraints(physics.model.ptr)


def test_static_ut_attachments_carry_the_device_weight(tmp_path):
    from dm_control import mujoco as dm_mujoco

    from myoassist_utils.compose import compose_env_model

    physics = dm_mujoco.Physics.from_xml_string(compose_env_model("myolegs22", "UTAnkleExo_L2"))
    m, d = physics.model.ptr, physics.data.ptr
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    stand = d.qpos.copy()
    human_q, human_v = [], []
    for j in range(m.njnt):
        if not is_device_name(m.joint(j).name):
            nq, nv = {0: (7, 6), 1: (4, 3)}.get(int(m.jnt_type[j]), (1, 1))
            human_q += range(m.jnt_qposadr[j], m.jnt_qposadr[j] + nq)
            human_v += range(m.jnt_dofadr[j], m.jnt_dofadr[j] + nv)
    for _ in range(2000):  # hold the human, let the device settle (zero command)
        mujoco.mj_step(m, d)
        d.qpos[human_q] = stand[human_q]
        d.qvel[human_v] = 0.0
    mujoco.mj_forward(m, d)
    assert np.abs(np.delete(d.qvel, human_v)).max() < 1e-6

    gait = GaitData()
    gait.add_data(mj_model=physics.model, mj_data=physics.data, target_velocity=0.0)
    attachments = gait.series_data["attachment_data"]
    assert len(attachments) == 6 and all(len(a["force"][-1]) == 3 for a in attachments.values())
    g = -m.opt.gravity[2]
    for side in ("dx", "sx"):
        mass = sum(
            m.body_mass[b] for b in range(m.nbody) if is_device_name(m.body(b).name) and m.body(b).name.endswith("_" + side)
        )
        lift = sum(a["force"][-1][2] for a in attachments.values() if a["device"].endswith("_" + side))
        assert mass == pytest.approx(0.95, abs=0.01)
        assert lift + _device_contact_z(m, d, side) == pytest.approx(mass * g, rel=0.01)

    path = tmp_path / "gait.json"
    gait.save_json_data(path)
    loaded = GaitData()
    loaded.read_json_data(path)
    assert loaded.series_data["attachment_data"] == attachments
