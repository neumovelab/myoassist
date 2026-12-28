import json
import dm_control.mujoco
import dm_control.mujoco.wrapper
import dm_control.mujoco.wrapper.core
import mujoco
import numpy as np
from rl_train.utils import numpy_utils

# mjtTrn values that the reports distinguish (joint actuators: N*m; tendon actuators: N).
TRANSMISSION_NAMES = {
    int(mujoco.mjtTrn.mjTRN_JOINT): "joint",
    int(mujoco.mjtTrn.mjTRN_JOINTINPARENT): "joint",
    int(mujoco.mjtTrn.mjTRN_TENDON): "tendon",
    int(mujoco.mjtTrn.mjTRN_SITE): "site",
    int(mujoco.mjtTrn.mjTRN_BODY): "body",
}
# Name suffixes of the body side: MSK and most devices use _r/_l, UTAnkleExo_L2 uses _dx/_sx.
SIDE_SUFFIXES = (("_r", "r"), ("_R", "r"), ("_dx", "r"), ("_l", "l"), ("_L", "l"), ("_sx", "l"))


def name_side(name: str):
    """'r' or 'l' from a name's side suffix, or None."""
    for suffix, side in SIDE_SUFFIXES:
        if name.endswith(suffix):
            return side
    return None


def actuator_side(model: mujoco.MjModel, idx: int):
    """'r', 'l' or None for actuator idx: from its name, then the name of its joint or tendon,
    then the bodies it acts on and their parents. The prosthesis actuators carry no side in
    their name (osl_ankle_torque_actuator), but their joints do."""
    side = name_side(model.actuator(idx).name)
    if side:
        return side
    trn, tid = int(model.actuator_trntype[idx]), int(model.actuator_trnid[idx, 0])
    bodies = []
    if trn in (mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtTrn.mjTRN_JOINTINPARENT):
        side = name_side(model.joint(tid).name)
        bodies = [int(model.jnt_bodyid[tid])]
    elif trn == mujoco.mjtTrn.mjTRN_TENDON:
        side = name_side(model.tendon(tid).name)
        for w in range(model.tendon_adr[tid], model.tendon_adr[tid] + model.tendon_num[tid]):
            if model.wrap_type[w] == mujoco.mjtWrap.mjWRAP_SITE:
                bodies.append(int(model.site_bodyid[model.wrap_objid[w]]))
            elif model.wrap_type[w] in (mujoco.mjtWrap.mjWRAP_SPHERE, mujoco.mjtWrap.mjWRAP_CYLINDER):
                bodies.append(int(model.geom_bodyid[model.wrap_objid[w]]))
    elif trn == mujoco.mjtTrn.mjTRN_SITE:
        bodies = [int(model.site_bodyid[tid])]
    elif trn == mujoco.mjtTrn.mjTRN_BODY:
        bodies = [tid]
    for body in bodies:
        while side is None and body > 0:
            side = name_side(model.body(body).name)
            body = int(model.body_parentid[body])
        if side:
            break
    return side


def is_muscle(model: mujoco.MjModel, idx: int) -> bool:
    return (
        int(model.actuator_gaintype[idx]) == mujoco.mjtGain.mjGAIN_MUSCLE
        or int(model.actuator_dyntype[idx]) == mujoco.mjtDyn.mjDYN_MUSCLE
    )


class GaitData:
    def __init__(
        self,
        #  *,
        #  mj_model,
        #  mj_data,
    ):
        # self.data = {
        #     "series_data":{}
        # }
        self.series_data = {
            "joint_data": {},  # joint_name: {"qpos":[], "qvel":[]}
            "actuator_data": {},  # actuator_name: {"force":[], "velocity":[], "ctrl":[]}
            "sensor_data": {},  # sensor_name: {"data":[]}
            "physics_data": {
                "contacts": {
                    "data": []  # [{"pos":[], "force":[], "torque":[], "geom1":[], "geom2":[]}]
                }
            },
            "target_data": {"target_velocity": []},
        }
        self.metadata = {
            "data_length": 0,
            # "sample_rate": 100,
        }

    def add_data(
        self,
        *,
        mj_model: dm_control.mujoco.wrapper.core.MjModel,
        mj_data: dm_control.mujoco.wrapper.core.MjData,
        target_velocity: float,
        printing=False,
    ):
        # TODO: there is no lumbar extension ctrl!!

        self.metadata["data_length"] += 1
        if "actuator_info" not in self.metadata:
            # Static per-actuator facts the reports need: muscle or device, body side, units, sign.
            model = getattr(mj_model, "ptr", mj_model)  # the native MjModel under the dm_control wrapper
            self.metadata["actuator_info"] = {
                model.actuator(idx).name: {
                    "transmission": TRANSMISSION_NAMES.get(int(model.actuator_trntype[idx]), "other"),
                    "ctrlrange": [float(v) for v in model.actuator_ctrlrange[idx]],
                    "muscle": is_muscle(model, idx),
                    "side": actuator_side(model, idx),
                }
                for idx in range(model.nu)
            }

        # for idx in range(mj_model.na):
        for idx in range(mj_model.nu):
            actuator_name = mj_model.actuator(idx).name
            actuator_data = mj_data.actuator(actuator_name)

            actuator_dict = self.series_data["actuator_data"].setdefault(
                f"{actuator_name}", {"force": [], "velocity": [], "ctrl": []}
            )

            actuator_dict["force"].append(numpy_utils.numpy2array(actuator_data.force.copy()))
            actuator_dict["velocity"].append(numpy_utils.numpy2array(actuator_data.velocity.copy()))
            actuator_dict["ctrl"].append(numpy_utils.numpy2array(actuator_data.ctrl.copy()))
            # `ctrl` is the excitation; `act` is the activation state (muscles, filtered motors).
            if mj_model.actuator(idx).actnum[0] > 0:
                act_adr = int(mj_model.actuator(idx).actadr[0])
                actuator_dict.setdefault("act", []).append([float(mj_data.act[act_adr])])
        for idx in range(mj_model.njnt):
            joint_name = mj_model.joint(idx).name
            joint_data = mj_data.joint(joint_name)

            joint_dict = self.series_data["joint_data"].setdefault(f"{joint_name}", {"qpos": [], "qvel": []})

            joint_dict["qpos"].append(numpy_utils.numpy2array(joint_data.qpos.copy()))
            joint_dict["qvel"].append(numpy_utils.numpy2array(joint_data.qvel.copy()))
            # Active actuator-driven joint moment (Nm). Slice into qfrc_actuator
            # for this joint's dof range (handles hinge/slide/ball/free uniformly).
            dof_start = mj_model.jnt_dofadr[idx]
            dof_end = mj_model.jnt_dofadr[idx + 1] if idx + 1 < mj_model.njnt else mj_model.nv
            qfrc = mj_data.qfrc_actuator[dof_start:dof_end].copy()
            joint_dict.setdefault("qfrc_actuator", []).append(numpy_utils.numpy2array(qfrc))
        for idx in range(mj_model.nsensor):
            sensor_name = mj_model.sensor(idx).name
            sensor_data = mj_data.sensor(sensor_name)
            sensor_dict = self.series_data["sensor_data"].setdefault(f"{sensor_name}", {"data": []})
            sensor_dict["data"].append(numpy_utils.numpy2array(sensor_data.data.copy()))
        contacts = []
        for i in range(mj_data.ncon):
            contact = mj_data.contact[i]
            force = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(mj_model.ptr, mj_data.ptr, i, force)
            contacts.append(
                {
                    "pos": contact.pos.copy().tolist(),
                    "force": force[:3].tolist(),
                    "torque": force[3:].tolist(),
                    "geom1": mj_model.id2name(contact.geom1, "geom"),
                    "geom2": mj_model.id2name(contact.geom2, "geom"),
                }
            )

        # contact_dict = self.series_data["physics_data"].setdefault(
        #     "contacts",
        #     {"data": []}
        # )
        contact_dict = self.series_data["physics_data"]["contacts"]
        contact_dict["data"].append(contacts)

        # target_data

        # target_velocity
        self.series_data["target_data"]["target_velocity"].append([target_velocity])

    def apply_to_env(
        self,
        *,
        time_index: int,
        mj_model: dm_control.mujoco.wrapper.core.MjModel,
        mj_data: dm_control.mujoco.wrapper.core.MjData,
    ):
        for idx in range(mj_model.nu):
            actuator_name = mj_model.actuator(idx).name
            actuator_data = mj_data.actuator(actuator_name)

            self.series_data["actuator_data"].setdefault(f"{actuator_name}", {"force": [], "velocity": [], "ctrl": []})
            actuator_data.force = self.series_data["actuator_data"][actuator_name]["force"][time_index]
            actuator_data.velocity = self.series_data["actuator_data"][actuator_name]["velocity"][time_index]
            actuator_data.ctrl = self.series_data["actuator_data"][actuator_name]["ctrl"][time_index]
        for idx in range(mj_model.njnt):
            joint_name = mj_model.joint(idx).name
            joint_data = mj_data.joint(joint_name)

            self.series_data["joint_data"].setdefault(f"{joint_name}", {"qpos": [], "qvel": []})
            joint_data.qpos = self.series_data["joint_data"][joint_name]["qpos"][time_index]
            joint_data.qvel = self.series_data["joint_data"][joint_name]["qvel"][time_index]

    def save_json_data(self, path):
        # for key in self.series_data.keys():
        #     self.series_data[key] = np.array(self.series_data[key])
        data = {"series_data": self.series_data, "metadata": self.metadata}
        # np.savez(path, **data)
        with open(path, "w") as json_file:
            json.dump(data, json_file, indent=4)

    def read_json_data(self, path):
        with open(path, "r") as json_file:
            data_loaded = json.load(json_file)
        self.series_data = data_loaded["series_data"]
        self.metadata = data_loaded["metadata"]
        # data_npz = np.load(path, allow_pickle=True)

        # data_dict = {key: data_npz[key].item() if key == "series_data" else data_npz[key] for key in data_npz.files}

        # # data_dict = dict(data_npz)
        # # print(f"{data_dict=}")
        # # print(f"{data_dict['series_data'].files}")
        # self.series_data = dict(data_dict["series_data"])
        # # self.hip_flexion_r = ref_data_dict["hip_flexion_r"]

    def get_contact_data(self, geom_name1: str, geom_name2: str):
        data = []
        for contact_data_list in self.series_data["physics_data"]["contacts"]["data"]:
            for contact_data in contact_data_list:
                if contact_data["geom1"] == geom_name1 and contact_data["geom2"] == geom_name2:
                    data.append(contact_data["force"])
                    break
                elif contact_data["geom2"] == geom_name1 and contact_data["geom1"] == geom_name2:
                    data.append([-f for f in contact_data["force"]])
                    break
            else:
                data.append([0, 0, 0])
        return data

    def print_brief_data(self):
        # No-op: every print below is commented out, so the loops that fed them only
        # iterated and discarded. Kept as the debug template -- uncomment to use.
        # print("=====================Start of GaitData==================")
        # print(f"{len(self.hip_flexion_r)=}, {self.hip_flexion_r[0]=}, {self.hip_flexion_r[-1]=}")
        # print("=====================Start of Series Data==================")
        # for j_key in self.series_data["joint_data"].keys():
        #     for property_key in self.series_data["joint_data"][j_key]:
        #         current_data = self.series_data["joint_data"][j_key][property_key]
        #         print(f"{j_key=},{property_key=},{len(current_data)=},{np.min(current_data)=},{np.max(current_data)=}")
        # for a_key in self.series_data["actuator_data"].keys():
        #     for property_key in self.series_data["actuator_data"][a_key]:
        #         current_data = self.series_data["actuator_data"][a_key][property_key]
        #         print(f"{a_key=},{property_key=},{len(current_data)=},{np.min(current_data)=},{np.max(current_data)=}")
        # print("=====================End of GaitData==================")
        pass

    def print_data_structure(self):
        def print_dict(d, indent=0):
            for key, value in d.items():
                if isinstance(value, dict):
                    print("    " * indent + str(key) + ": ")
                    print_dict(value, indent + 1)
                elif isinstance(value, list):
                    print("    " * indent + str(key) + ": [length=" + str(len(value)) + "]")
                else:
                    print("    " * indent + str(key) + ": " + str(value))

        print_dict(self.series_data)
