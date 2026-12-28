"""Put a composed device on its equality constraints at a CO reset.

The reflex reset writes the human pose (keyframe, then the CMA-ES pose parameters) and leaves
every other DOF at the keyframe. A device whose DOFs equality constraints tie to the human
(UTAnkleExo_L2's free-rooted parts on their connects, STRIDE_L2's linkage on the ankle) then
starts off its constraints, at rest while the pelvis moves, and the solver tears it into place in
the first steps (UTAnkleExo_L2: 12-36 mm off, 350-390 N). The RL env closes these at reset
(``MyoAssistLegImitation._place_unreferenced_dofs_on_equality_constraints``); this is the same
Gauss-Newton on MuJoCo's equality residual, over the device DOFs and the equalities that involve
a device object only, so the human pose is left as set and a model without such equalities
(bare MSK, rigidly mounted devices) is not touched.
"""

from __future__ import annotations

import mujoco
import numpy as np

from rl_train.analyzer.gait_data import is_device_name

MAX_ITERATIONS = 20
TOLERANCE = 1e-10
MAX_RESIDUAL = 1e-6  # m or rad; a misplaced device is off by millimetres

_DOFS_PER_JOINT = {mujoco.mjtJoint.mjJNT_FREE: 6, mujoco.mjtJoint.mjJNT_BALL: 3}
_EQ_OBJ_TYPE = {
    mujoco.mjtEq.mjEQ_JOINT: mujoco.mjtObj.mjOBJ_JOINT,
    mujoco.mjtEq.mjEQ_TENDON: mujoco.mjtObj.mjOBJ_TENDON,
}


def device_dofs(model: mujoco.MjModel) -> np.ndarray:
    """DOF indices of the device joints (joints with an assist_sim device name)."""
    dofs = []
    for j in range(model.njnt):
        if is_device_name(model.joint(j).name):
            start = model.jnt_dofadr[j]
            dofs.extend(range(start, start + _DOFS_PER_JOINT.get(int(model.jnt_type[j]), 1)))
    return np.asarray(dofs, dtype=int)


def device_equalities(model: mujoco.MjModel) -> np.ndarray:
    """Ids of the equality constraints with at least one device object (attachments to the human
    and constraints inside the device)."""
    ids = []
    for eq in range(model.neq):
        eq_type = int(model.eq_type[eq])
        objtype = _EQ_OBJ_TYPE.get(eq_type, int(model.eq_objtype[eq]))
        for oid in (int(model.eq_obj1id[eq]), int(model.eq_obj2id[eq])):
            if oid >= 0 and is_device_name(mujoco.mj_id2name(model, objtype, oid)):
                ids.append(eq)
                break
    return np.asarray(ids, dtype=int)


def _residual_and_jacobian(model, data, eq_ids):
    mujoco.mj_fwdPosition(model, data)
    nefc = data.nefc
    rows = np.flatnonzero(
        (data.efc_type[:nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & np.isin(data.efc_id[:nefc], eq_ids)
    )
    if mujoco.mj_isSparse(model):
        jacobian = np.zeros((nefc, model.nv))
        mujoco.mju_sparse2dense(
            jacobian, data.efc_J, data.efc_J_rownnz[:nefc], data.efc_J_rowadr[:nefc], data.efc_J_colind
        )
    else:
        jacobian = data.efc_J[: nefc * model.nv].reshape(nefc, model.nv)
    return data.efc_pos[rows].copy(), jacobian[rows].copy()


def place_device_on_equalities(model: mujoco.MjModel, data: mujoco.MjData, dofs=None, eq_ids=None) -> float:
    """Move the device DOFs onto the device equalities and put their velocity on the constraint
    tangent. Returns the largest remaining residual; raises if the constraints cannot close.
    A no-op (returns 0) when the model has no device DOFs or device equalities."""
    dofs = device_dofs(model) if dofs is None else dofs
    eq_ids = device_equalities(model) if eq_ids is None else eq_ids
    if len(dofs) == 0 or len(eq_ids) == 0:
        return 0.0
    residual, jacobian = _residual_and_jacobian(model, data, eq_ids)
    for _ in range(MAX_ITERATIONS):
        if np.max(np.abs(residual), initial=0.0) < TOLERANCE:
            break
        step = np.zeros(model.nv)
        step[dofs] = -np.linalg.lstsq(jacobian[:, dofs], residual, rcond=None)[0]
        mujoco.mj_integratePos(model, data.qpos, step, 1.0)
        residual, jacobian = _residual_and_jacobian(model, data, eq_ids)
    worst = float(np.max(np.abs(residual), initial=0.0))
    if worst >= MAX_RESIDUAL:
        raise RuntimeError(
            f"the device equality constraints cannot close at this pose: residual {worst:.3g} after "
            f"{MAX_ITERATIONS} iterations"
        )
    correction = np.zeros(model.nv)
    correction[dofs] = -np.linalg.lstsq(jacobian[:, dofs], jacobian @ data.qvel, rcond=None)[0]
    data.qvel[:] += correction
    mujoco.mj_forward(model, data)
    return worst
