# Author(s): Chun Kwang Tan <cktan.neumove@gmail.com>, Calder Robbins <robbins.cal@northeastern.edu>
"""
implemented from:
- Song and Geyer. "A neural circuitry that emphasizes
spinal feedback generates diverse behaviours of human locomotion." The
Journal of physiology, 2015.
"""

from __future__ import division  # '/' always means non-truncating division
import numpy as np
import mujoco
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="gymnasium.core")

from .reflex_ctrl import MyoLocoCtrl
from ctrl_optim.ctrl.param_layout import REFLEX_GAIN_SET, ParamLayout, gain_shift


import copy
from ctrl_optim.ctrl.exo.fourparam_spline_ctrl import FourParamSplineController
from ctrl_optim.ctrl.exo.npoint_spline_ctrl import NPointSplineController

# Model source: the shared MyoAssist compose pipeline (human MSK + assistive
# device + terrain -> a loadable MJCF string), and CO's own reach-free env.
# The env is defined by raw registry keys (``msk_key`` + ``device_key``);
# ``python -m assist_sim list`` enumerates the valid set.
from myoassist_utils.compose import compose_env_model
from ctrl_optim.ctrl.reflex.reflex_env import ReflexEnvV0


class myoLeg_reflex(object):
    reflexDataList = [
        "theta",
        "dtheta",
        "theta_f",
        "dtheta_f",
        "pelvis_pos",
        "pelvis_vel",
    ]

    legDatalist = [
        "load_ipsi",
        "talus_contra_pos",
        "talus_contra_vel",
        "phi_hip",
        "phi_knee",
        "phi_ankle",
        "dphi_hip",
        "dphi_knee",
        "alpha",
        "dalpha",
        "alpha_f",
        "F_GLU",
        "F_VAS",
        "F_SOL",
        "F_GAS",
        "F_HAM",
        "F_HAB",
        "F_FDL",
    ]

    reflexOutputList = [
        "spinal_control_phase",
        "supraspinal_command",
        "moduleOutputs",
    ]

    # if 3D, also include hip adduction
    pose_key = [
        "pelvis_tilt",
        "hip_flexion_r",
        "hip_flexion_l",
        "knee_angle_r",
        "knee_angle_l",
        "ankle_angle_r",
        "ankle_angle_l",
        "vel_pelvis_tx",
        "hip_adduction_r",
        "hip_adduction_l",
        "hip_rotation_r",
        "hip_rotation_l",
    ]
    pose_map = dict(zip(pose_key, range(len(pose_key))))

    init_act_key = [
        "GLU_r",
        "HFL_r",
        "HAM_r",
        "RF_r",
        "BFSH_r",
        "GAS_r",
        "SOL_r",
        "VAS_r",
        "TA_r",
        "GLU_l",
        "HFL_l",
        "HAM_l",
        "RF_l",
        "BFSH_l",
        "GAS_l",
        "SOL_l",
        "VAS_l",
        "TA_l",
        "HAB_r",
        "HAD_r",
        "HAB_l",
        "HAD_l",
    ]
    init_act_map = dict(zip(init_act_key, range(len(init_act_key))))

    mus_len_key = []
    mus_len_map = dict(zip(mus_len_key, range(len(mus_len_key))))

    DEFAULT_INIT_MUSC = {}  # Mainly for hand-tuning initial muscle stimulations.
    CONTROL_PARAM = []
    JNT_OPTIM = {}
    height_offset = 0
    SENSOR_DATA = {"body": {}, "r_leg": {}, "l_leg": {}}

    def __init__(
        self,
        seed=0,
        dt=0.01,
        mode="2D",
        sim_time=20,
        init_pose="walk_left",
        control_params=np.ones(
            56,
        ),
        slope_deg=0,
        delayed=True,
        exo_bool=True,
        n_points=4,
        use_4param_spline=False,
        fixed_exo=False,
        max_torque=10.0,
        leg_model=None,
        msk_key=None,
        device_key=None,
        terrain=None,
        reflex_mode=None,
        optimize_stiffness=False,
        ankle_range=None,
        ankle_range_side="r",
        optimize_impedance=False,
        reflex_gain_set=REFLEX_GAIN_SET,
    ):

        self.dt = dt
        self.exo_bool = exo_bool
        self.n_points = n_points
        self.use_4param_spline = use_4param_spline
        self.fixed_exo = fixed_exo
        self.max_torque = max_torque
        self.leg_model = leg_model
        # Bilateral / amputee reflex: independent per-leg reflex parameter blocks
        # [r_leg | l_leg] (vs the symmetric default that mirrors one block to both
        # legs).  amp uses the same doubled layout; it adds prosthetic tolerance
        # (removed muscles, empty groups, and the df+pf prosthetic ankle).
        self.reflex_mode = reflex_mode
        self.is_bilat = reflex_mode in ("bilat", "amp")
        # Device-stiffness optimization: 2 normalized pf/df prosthetic-ankle spring
        # parameters in the vector tail (feet with a df_/pf_ankle_angle joint pair).
        self.optimize_stiffness = optimize_stiffness
        # Ankle ROM: a hard [lo, hi] rad constraint (per-step qpos clamp + qvel zero)
        # swept from the optimization config, on the ankle(s) of ankle_range_side
        # ("r", "l", or "both"). It is a study constraint and needs no device.
        self.ankle_range = ankle_range
        if ankle_range_side not in ("r", "l", "both"):
            raise ValueError(f"ankle_range_side must be 'r', 'l', or 'both'; got {ankle_range_side!r}")
        self.ankle_range_side = ankle_range_side
        # Powered-prosthesis impedance control: a four-phase impedance controller
        # drives the powered prosthetic joints, and its gains (12 per joint) are the
        # last tail of the vector.  See ctrl/prosthetic/impedance_ctrl.py.
        self.optimize_impedance = optimize_impedance
        self.ProsCtrl = None
        # The gait2392-lineage 80-muscle model (myolegs) uses POSITIVE knee flexion,
        # while the reflex controller is written for the myoLeg NEGATIVE-flexion
        # convention (22/26).  Read/write the knee through this sign so the same
        # controller drives both; it is identity (+1) for 22/26.
        self.knee_sign = -1.0 if leg_model == "80" else 1.0

        # spline_params is 0 when the exo is off.  The parameter layout is built
        # after the env, because the impedance tail size comes from the model.
        if self.exo_bool and not use_4param_spline and n_points < 1:
            raise ValueError("Number of spline points must be at least 1")
        spline_params = (4 if use_4param_spline else n_points * 2) if self.exo_bool else 0

        self.muscle_labels = {}
        self.muscles_dict = {}
        self.muscle_Fmax = {}
        self.muscle_L0 = {}
        self.muscle_LT = {}
        self.torque_dict = {}

        self.dt = dt
        self.seed = seed
        self.mode = mode
        self.init_pose = init_pose

        # Desired slope degree; by default, a slope of 0 does not utilize the heightfield
        self.slope_deg = slope_deg

        # Myosuite setup
        self.sim_time = sim_time
        self.timestep_limit = int(self.sim_time / self.dt)

        self.init_pose = init_pose

        # Slope (and other terrain) now comes through the compose pipeline as a
        # ``terrain`` config -- the model is composed and pre-seated on the tilted
        # plane by compose.  ``slope_deg`` is derived metadata (the course grade)
        # for the eval camera / cost / display; it no longer drives geometry here.

        # Model source: compose human MSK + assistive device (+ terrain) into a
        # loadable MJCF string via the shared pipeline.  The env is defined by raw
        # registry keys -- ``python -m assist_sim list`` enumerates the valid set.
        if not msk_key or not device_key:
            raise ValueError(
                "myoLeg_reflex requires explicit msk_key and device_key (raw assist_sim "
                f"registry keys); got msk_key={msk_key!r}, device_key={device_key!r}. "
                "See `python -m assist_sim list` for the valid keys."
            )
        self.msk_key = msk_key
        self.device_key = device_key
        # planar_root=True: re-orient the 3D-lineage MSKs (myolegs26 / myolegs) to
        # the myolegs22 frame + named pelvis DOF root so this (2D-frame-calibrated)
        # reflex controller can drive them.  No-op on myolegs22.  RL does not set
        # it, so the RL build keeps the floating freejoint base untouched.
        model_xml = compose_env_model(self.msk_key, self.device_key, terrain=terrain, planar_root=True)

        # Determine movement dimension from mode
        mvt_dim = 2 if mode == "2D" else 3

        self.delayed = delayed
        # !!! IMPT: Set timestep to 0.0005 ms (half a milisec) after env creation below
        self.frame_skip = 10  # Default for Myosuite environments. skip of 10 means each step() is 1 ms (0.01 sec)
        if self.delayed:
            self.frame_skip = 1  # Prepare for 1 ms (0.001 sec) timestep

        # CO's own reach-free env (see reflex_env.ReflexEnvV0).  Built directly
        # rather than via gym.make so no wrappers (TimeLimit/OrderEnforcing) sit
        # between CO and the sim; .sim/.step/.reset/.forward/.dt are exposed
        # identically to the old wrapped env.
        self.env = ReflexEnvV0(
            model_path=model_xml, normalize_act=False, joint_random_range=(0, 0), frame_skip=self.frame_skip, seed=seed
        )

        # Because we have a 2.5 ms delay for the hip, so the minimum timestep for the underlying simulator has to be 0.5 ms
        # Modify it after creating the environment
        # NOTE: MinDelay modified to 1ms, instead of 0.5ms
        if self.delayed:
            self.env.sim.model.opt.timestep = 0.001
            self.env.forward()

        # Timekeeping
        self.dt = self.env.dt
        self.sim_time = sim_time
        self.timestep_limit = int(self.sim_time / self.dt)

        # The impedance controller finds the powered prosthetic joints in the model.
        if self.optimize_impedance:
            from ctrl_optim.ctrl.prosthetic.impedance_ctrl import ProsthesisImpedanceController

            self.ProsCtrl = ProsthesisImpedanceController(self.env.sim.model)

        # Parameter-vector layout: the single source of truth for block sizes
        # (ctrl_optim/param_layout.py).  The bilateral / stiffness / impedance
        # tails are added by their respective features.
        self.layout = ParamLayout(
            mode,
            bilateral=self.is_bilat,
            spline=spline_params,
            stiffness=2 if self.optimize_stiffness else 0,
            impedance=self.ProsCtrl.n_params if self.ProsCtrl is not None else 0,
        )
        # Reflex gain set of the parameters (param_layout.REFLEX_GAIN_SET): the controller reads
        # p + gain_shift, so that a set-1 file (from before the 2D retune) runs as it was made.
        if reflex_gain_set not in (1, REFLEX_GAIN_SET):
            raise ValueError(f"reflex_gain_set must be 1 or {REFLEX_GAIN_SET}, got {reflex_gain_set!r}")
        self.reflex_gain_set = reflex_gain_set
        self.gain_shift = np.zeros(self.layout.total)
        if reflex_gain_set == REFLEX_GAIN_SET:
            base_shift = gain_shift(mode, self.is_bilat, init_pose)
            self.gain_shift[: len(base_shift)] = base_shift
        expected_params = self.layout.total
        if len(control_params) != expected_params:
            raise ValueError(
                f"myoLeg_reflex: expected {expected_params} parameters for mode={mode} "
                f"(spline={spline_params}, impedance={self.layout.impedance}), got {len(control_params)}"
            )

        self.CONTROL_PARAM = control_params

        self.update_init_pose_param_cmaes(self._set1_params()[self.layout.slice_pose()])

        # Store the action space for number of muscles
        self.action_space = self.env.sim.model.nu

        # Fixed variable declarations
        self.footstep = {}
        self.footstep["n"] = 0
        self.footstep["new"] = False
        self.footstep["r_contact"] = 0
        self.footstep["l_contact"] = 0

        self._set_muscle_groups()
        self._set_torque_act()
        # muscle_dict=self.muscles_dict
        self.ReflexCtrl = MyoLocoCtrl(control_dimension=mvt_dim, timestep=self.dt, delayed=delayed)

        # Initialize controllers with parameters
        if self.exo_bool:
            if self.use_4param_spline:
                self.ExoCtrl_R = FourParamSplineController(dt=self.dt, max_torque=self.max_torque, fixed_exo=self.fixed_exo)
                self.ExoCtrl_L = FourParamSplineController(dt=self.dt, max_torque=self.max_torque, fixed_exo=self.fixed_exo)
            else:
                self.ExoCtrl_R = NPointSplineController(dt=self.dt, n_points=self.n_points, max_torque=self.max_torque)
                self.ExoCtrl_L = NPointSplineController(dt=self.dt, n_points=self.n_points, max_torque=self.max_torque)
        else:
            # Create dummy controllers when exo is disabled
            self.ExoCtrl_R = None
            self.ExoCtrl_L = None

        self.flagExo(exo_bool)

        # Accessor for LocoCtrl
        self.cp = self.ReflexCtrl.cp

    def _set1_params(self) -> np.ndarray:
        """The parameter vector in gain-set-1 terms (p + gain_shift), which the reflex and pose
        functions read; the device tails are unshifted."""
        params = np.asarray(self.CONTROL_PARAM, dtype=float)
        return params + self.gain_shift if self.gain_shift.any() else params

    def reset(self, params=None):
        self.env.reset()

        if params is not None:
            self.CONTROL_PARAM = params

        # Validate parameter length against the layout (single source of truth).
        if len(self.CONTROL_PARAM) != self.layout.total:
            raise ValueError(f"Expected {self.layout.total} parameters, got {len(self.CONTROL_PARAM)}")

        set1_params = self._set1_params()
        pose_params = set1_params[self.layout.slice_pose()]
        self.update_init_pose_param_cmaes(pose_params)
        reflex_params = set1_params[self.layout.slice_reflex()]

        # Exo spline tail (empty slice when the exo is disabled)
        spline_params_values = self.CONTROL_PARAM[self.layout.slice_spline()]

        # Reset controllers with appropriate parameters
        if self.exo_bool:  # Only reset exo controllers if exo is enabled
            self.ExoCtrl_R.reset(spline_params_values)
            self.ExoCtrl_L.reset(spline_params_values)

        # Device stiffness: write the pf/df prosthetic-ankle springs before seating,
        # so the model settles against the candidate's stiffness, not the XML default.
        if self.layout.stiffness:
            from ctrl_optim.ctrl.prosthetic.ankle_stiffness import apply_stiffness

            p_pf, p_df = self.CONTROL_PARAM[self.layout.slice_stiffness()]
            self.last_pf_stiffness, self.last_df_stiffness = apply_stiffness(self.env.sim, p_pf, p_df)

        # Powered-prosthesis impedance gains (K, B, theta_eq per phase per joint).
        if self.layout.impedance:
            self.ProsCtrl.set_params(self.CONTROL_PARAM[self.layout.slice_impedance()])

        self.set_init_pose(key_name=self.init_pose)
        self.adjust_initial_pose_cmaes()
        self.adjust_model_height()
        self._apply_rom_clamp()
        self._place_device()

        if self.delayed:
            # Make one single timestep to obtain the joint velocities after reset.
            # Mainly for delayed version, since joint velocities are also used in reflex module output calculations
            self.env.step(
                np.zeros(
                    self.action_space,
                )
            )

        # Reset reflex controller with new data after pose has been set
        # Allows the correct initial values to be updated into the controller
        self.get_sensor_data()
        self.ReflexCtrl.reset_spinal_phases(self.init_pose)
        self.ReflexCtrl.reset_delay_buffers(self.SENSOR_DATA, self.init_pose, self.DEFAULT_INIT_MUSC)  # , updateFlag=True
        self.ReflexCtrl.reset(reflex_params)
        if self.ProsCtrl is not None:
            self.ProsCtrl.reset(self.init_pose)

    def _apply_prosthesis(self, new_act):
        """Write the powered-prosthesis controls into new_act.  No-op without the
        impedance controller.  The load sensor is the foot ground force of that side
        (load_ipsi, in body weights), not delayed: the device has its own sensors."""
        if self.ProsCtrl is None:
            return
        loads = {side: self.SENSOR_DATA[f"{side}_leg"]["load_ipsi"] for side in self.ProsCtrl.sides}
        self.ProsCtrl.apply(self.env.sim.data, loads, new_act)

    def _step_env(self, new_act):
        """Advance the env by one control step.

        Without a powered prosthesis this is ``env.step``.  With one, the physics
        substeps run one at a time, and the impedance torque law runs again before
        each substep (the phases stay as ``_apply_prosthesis`` set them).  Otherwise
        it does what ``env.step`` does: it sets ``data.ctrl``, advances the same
        number of substeps, and calls ``env.forward``.  The env observes the main
        sim, so ``env.forward`` runs ``mj_forward`` and the touch sensors (the foot
        loads) read the new state.
        """
        if self.ProsCtrl is None:
            self.env.step(new_act)
            return
        sim = self.env.sim
        n_frames = int(self.env.dt / sim.step_duration)  # as in myosuite Robot.step
        sim.data.ctrl[:] = new_act
        for k in range(n_frames):
            if k:
                self.ProsCtrl.write_controls(sim.data, sim.data.ctrl)
            sim.advance(substeps=1, render=False)
        self.env.forward()

    def _rom_ankle_joints(self):
        """Ankle joints that the ROM clamp holds: those of ankle_range_side.  A side
        with no biological ankle (a prosthesis) is skipped by clamp_joint_rom."""
        sides = ("r", "l") if self.ankle_range_side == "both" else (self.ankle_range_side,)
        return tuple(f"ankle_angle_{side}" for side in sides)

    def _floor_checked_bodies(self):
        """Bodies (from index 2) whose origin check_pose_validity holds above the floor: all but
        those excluded from contact with the world body. Cached."""
        if not hasattr(self, "_floor_bodies"):
            model = self.env.sim.model.ptr
            # An exclude's signature is (body1 << 16) + body2 with body1 < body2; with the world, body2.
            off_floor = {int(sig) for sig in model.exclude_signature if int(sig) >> 16 == 0}
            self._floor_bodies = np.array([b for b in range(2, model.nbody) if b not in off_floor], dtype=int)
        return self._floor_bodies

    def _place_device(self):
        """Close the device's equality constraints at the reset pose (see ctrl/device_equalities.py)."""
        from ctrl_optim.ctrl.device_equalities import device_dofs, device_equalities, place_device_on_equalities

        model, data = self.env.sim.model.ptr, self.env.sim.data.ptr
        if not hasattr(self, "_device_eq"):
            self._device_eq = (device_dofs(model), device_equalities(model))
        place_device_on_equalities(model, data, *self._device_eq)

    def _apply_rom_clamp(self):
        """Hard-clamp the selected ankle(s) into the configured ROM after a physics
        step (qpos into [lo, hi], qvel zeroed at a limit).  No-op when ankle_range is
        unset.  See ctrl/exo/joint_rom.py and the MYOASSIST_FEATURES decision log."""
        if self.ankle_range is None:
            return
        from ctrl_optim.ctrl.exo.joint_rom import clamp_joint_rom

        hit = clamp_joint_rom(self.env.sim, self._rom_ankle_joints(), self.ankle_range[0], self.ankle_range[1])
        if hit:
            self.env.forward()

    def run_reflex_step(self, data_list=None):
        # Run a step of the Mujoco env and Reflex controller
        is_done = False

        if data_list is not None:
            # Set the debug mode first, before updating controller
            self.ReflexCtrl.debug_mode = True

        # out_dict = self.get_sensor_data()
        # new_act = self.reflex2mujoco(self.update(out_dict))
        self.get_sensor_data()
        new_act = self.reflex2mujoco(self.update(self.SENSOR_DATA))
        self._apply_prosthesis(new_act)

        if data_list is not None:
            plt_dict = self.get_plot_data(data_list)
            plt_dict["muscle_stim"] = new_act

            if self.footstep["new"]:
                plt_dict["new_step"] = 1
            else:
                plt_dict["new_step"] = 0

        self._step_env(new_act)
        self._apply_rom_clamp()

        self.update_footstep()

        body_xquat = self.env.sim.data.body("pelvis").xquat.copy()
        world_com_xpos = self.env.sim.data.body("pelvis").xpos.copy()
        pelvis_euler = self.get_intrinsic_EulerXYZ(body_xquat)

        # Check if the simulation is still alive (height of pelvs still above threshold, has not fallen down yet)
        if world_com_xpos[2] < 0.65:  # (Emprical testing) Even for very bent knee walking, height of pelvis is about 0.78
            is_done = True
        if pelvis_euler[1] < np.deg2rad(-60) or pelvis_euler[1] > np.deg2rad(60):
            # Punish for too much pitch of pelvis
            is_done = True

        # Replace the data dict with required outputs
        if data_list is not None:
            out_dict = plt_dict

        return [out_dict, np.round(self.env.sim.data.time, 2), new_act, is_done]

    def update(self, obs_dict):
        return self.ReflexCtrl.update(obs_dict)

    def set_control_params(self, params):
        self.ReflexCtrl.set_control_params(params)

    def get_plot_data(self, data_list):

        self.get_sensor_data()

        plt_dict = {}
        for item in data_list:
            if item in self.reflexDataList:
                plt_dict[item] = self.SENSOR_DATA["body"][item]
            elif item in self.legDatalist:
                plt_dict[f"r_{item}"] = self.SENSOR_DATA["r_leg"][item]
                plt_dict[f"l_{item}"] = self.SENSOR_DATA["l_leg"][item]
            elif item in self.reflexOutputList:
                temp_attr = copy.deepcopy(getattr(self.ReflexCtrl, item))
                plt_dict[f"r_{item}"] = temp_attr["r_leg"]
                plt_dict[f"l_{item}"] = temp_attr["l_leg"]

        return plt_dict

    def get_sensor_data(self):

        # Calculating intrinsic Euler angles (in body frame)
        body_xquat = self.env.sim.data.body("pelvis").xquat.copy()
        world_com_xpos = self.env.sim.data.body("pelvis").xpos.copy()
        world_com_xvel = self.env.sim.data.object_velocity("pelvis", "body", local_frame=False)[0].copy()

        torso_euler = self.get_intrinsic_EulerXYZ(body_xquat)
        torso_euler_vel = self.env.sim.data.object_velocity("torso", "body", local_frame=True)[1].copy()

        self.SENSOR_DATA["body"]["theta"] = torso_euler[1]  # Forward tilt (+)
        self.SENSOR_DATA["body"]["dtheta"] = (
            -1 * torso_euler_vel[1]
        )  # velocity about z-axis (z-axis points to the right of the model), forward (+)
        self.SENSOR_DATA["body"]["theta_f"] = torso_euler[0]  # Right roll (+), Left roll (-)
        self.SENSOR_DATA["body"]["dtheta_f"] = torso_euler_vel[0]  # Right roll (+)

        temp_pelvis_euler = self.get_intrinsic_EulerXYZ(self.env.sim.data.body("pelvis").xquat.copy())
        temp_pelvis_euler_vel = self.env.sim.data.object_velocity("pelvis", "body", local_frame=True)[1].copy()

        pelvis_tilt = temp_pelvis_euler[1]
        pelvis_tilt_vel = -1 * temp_pelvis_euler_vel[2]

        # self.SENSOR_DATA['body']['theta'] = pelvis_euler[1] # Forward tilt (+) after conversion
        # self.SENSOR_DATA['body']['dtheta'] = -1*pelvis_euler_vel[1][2] # velocity about z-axis (z-axis points to the right of the model), forward (+)
        # self.SENSOR_DATA['body']['theta_f'] = pelvis_euler[0] - np.deg2rad(90) # Right roll (+), Left list (-)
        # self.SENSOR_DATA['body']['dtheta_f'] = pelvis_euler_vel[1][0] # Right roll (+)

        # Calculating sagittal plane local coordinates
        x_local, y_local = self.rotate_frame(
            world_com_xpos[0], world_com_xpos[1], -1 * temp_pelvis_euler[2]
        )  # Yaw, Left (+) Right (-)
        dx_local, dy_local = self.rotate_frame(world_com_xvel[0], world_com_xvel[1], -1 * temp_pelvis_euler[2])

        self.SENSOR_DATA["body"]["pelvis_pos"] = np.array(
            [x_local, y_local]
        )  # Local coord (+ direction) [(Forward), (Leftward)]
        self.SENSOR_DATA["body"]["pelvis_vel"] = np.array(
            [dx_local, dy_local]
        )  # Local coord (+ direction) [(Forward), (Leftward)]
        self.SENSOR_DATA["body"]["pelvis_tilt"] = pelvis_tilt  # Forward tilt (+) after conversion
        self.SENSOR_DATA["body"]["pelvis_tilt_vel"] = (
            pelvis_tilt_vel  # velocity about z-axis (z-axis points to the right of the model), forward (+)
        )

        # self.SENSOR_DATA['body']['lumbar_pos'] = -1*self.env.sim.data.joint('lumbar_flexion').qpos[0].copy() # Positive: Forward lean (After conversion)
        # self.SENSOR_DATA['body']['lumbar_vel'] = -1*self.env.sim.data.joint('lumbar_flexion').qvel[0].copy()

        # GRF from foot contact sensor values
        temp_right = self.env.sim.data.sensor("r_foot").data[0].copy() + self.env.sim.data.sensor("r_toes").data[0].copy()
        temp_left = self.env.sim.data.sensor("l_foot").data[0].copy() + self.env.sim.data.sensor("l_toes").data[0].copy()

        self.SENSOR_DATA["r_leg"]["load_ipsi"] = temp_right / (np.sum(self.env.sim.model.body_mass) * 9.8)
        self.SENSOR_DATA["l_leg"]["load_ipsi"] = temp_left / (np.sum(self.env.sim.model.body_mass) * 9.8)

        for s_leg, s_legc in zip(["r_leg", "l_leg"], ["l_leg", "r_leg"]):
            # GRF data for spinal phrases
            self.SENSOR_DATA[s_leg]["contact_ipsi"] = 1 if self.SENSOR_DATA[s_leg]["load_ipsi"] > 0.1 else 0
            self.SENSOR_DATA[s_leg]["contact_contra"] = 1 if self.SENSOR_DATA[s_legc]["load_ipsi"] > 0.1 else 0
            self.SENSOR_DATA[s_leg]["load_contra"] = self.SENSOR_DATA[s_legc]["load_ipsi"]

            placement_body = self._placement_body(s_legc[0])
            tal_world_xpos = self.env.sim.data.body(placement_body).xpos.copy()
            tal_world_xvel = self.env.sim.data.object_velocity(placement_body, "body", local_frame=False)[0].copy()

            tal_x_local, tal_y_local = self.rotate_frame(tal_world_xpos[0], tal_world_xpos[1], -1 * temp_pelvis_euler[2])
            tal_dx_local, tal_dy_local = self.rotate_frame(tal_world_xvel[0], tal_world_xvel[1], -1 * temp_pelvis_euler[2])

            # Alpha tgt calculations
            self.SENSOR_DATA[s_leg]["talus_contra_pos"] = np.array([tal_x_local, tal_y_local])
            self.SENSOR_DATA[s_leg]["talus_contra_vel"] = np.array([tal_dx_local, tal_dy_local])
            # object_velocity from DMcontrol - {https://github.com/deepmind/dm_control/blob/d6f9cb4e4a616d1e1d3bd8944bc89541434f1d49/dm_control/mujoco/wrapper/core.py#L481}

            # Leg joint angles
            knee_name, knee_k = self._knee_joint(s_leg[0])
            self.SENSOR_DATA[s_leg]["phi_hip"] = np.pi - self.env.sim.data.joint(f"hip_flexion_{s_leg[0]}").qpos[0].copy()
            self.SENSOR_DATA[s_leg]["phi_knee"] = np.pi + knee_k * self.env.sim.data.joint(knee_name).qpos[0].copy()
            self.SENSOR_DATA[s_leg]["phi_ankle"] = 0.5 * np.pi - self._reflex_ankle_angle(s_leg[0])
            try:
                mtp = self.env.sim.data.joint(f"mtp_angle_{s_leg[0]}").qpos[0].copy()
            except KeyError:
                mtp = 0.0  # no toe (mtp) joint on the prosthetic side
            self.SENSOR_DATA[s_leg]["phi_mtp"] = 0.5 * np.pi - mtp

            self.SENSOR_DATA[s_leg]["dphi_hip"] = -1 * self.env.sim.data.joint(f"hip_flexion_{s_leg[0]}").qvel[0].copy()
            self.SENSOR_DATA[s_leg]["dphi_knee"] = knee_k * self.env.sim.data.joint(knee_name).qvel[0].copy()

            # Check sign - BODY FRAME ALPHA
            self.SENSOR_DATA[s_leg]["alpha"] = self.SENSOR_DATA[s_leg]["phi_hip"] - 0.5 * self.SENSOR_DATA[s_leg]["phi_knee"]
            self.SENSOR_DATA[s_leg]["dalpha"] = (
                -1 * self.SENSOR_DATA[s_leg]["dphi_hip"] - 0.5 * self.SENSOR_DATA[s_leg]["dphi_knee"]
            )  # Hip flexion vel (-), Knee flexion vel (-)  Only for dalpha calculations
            # if self.mode == '3D':
            #     self.SENSOR_DATA[s_leg]['phi_hip_add'] = (self.env.sim.data.joint(f"hip_adduction_{s_leg[0]}").qpos[0].copy() + 0.5*np.pi) # Inwards (Add, +), Outwards (Abd, -), for alpha_f

            if self.mode == "3D":
                self.SENSOR_DATA[s_leg]["phi_hip_add"] = (
                    self.env.sim.data.joint(f"hip_adduction_{s_leg[0]}").qpos[0].copy() + 0.5 * np.pi
                )  # Inwards (Add, +), Outwards (Abd, -), for alpha_f
                self.SENSOR_DATA[s_leg]["phi_hip_rot"] = (
                    self.env.sim.data.joint(f"hip_rotation_{s_leg[0]}").qpos[0].copy()
                )  # Inwards (Rot, +), Outwards (Rot, -), for alpha_rot
                self.SENSOR_DATA[s_leg]["dphi_hip_rot"] = (
                    self.env.sim.data.joint(f"hip_rotation_{s_leg[0]}").qvel[0].copy()
                )  # Inwards (Rot, +), Outwards (Rot, -), for alpha_rot
            else:
                self.SENSOR_DATA[s_leg]["phi_hip_add"] = 0 + 0.5 * np.pi  # Inwards (Add, +), Outwards (Abd, -), for alpha_f
                self.SENSOR_DATA[s_leg]["phi_hip_rot"] = 0  # Inwards (Rot, +), Outwards (Rot, -), for alpha_rot
                self.SENSOR_DATA[s_leg]["dphi_hip_rot"] = 0  # Inwards (Rot, +), Outwards (Rot, -), for alpha_rot

            temp_mus_force = self.env.sim.data.actuator_force.copy()
            # temp_mus_len = self.env.sim.data.actuator_length.copy()
            # temp_mus_vel = self.env.sim.data.actuator_velocity.copy()

            def _group_force(group):
                # Total group force normalized by total group Fmax -> a scalar for
                # any group size (single-actuator 22/26 groups and multi-actuator
                # 80-muscle groups alike).  An empty group -- a muscle amputated away
                # on the prosthetic side of an amp model -- reads 0, not NaN.
                ids = self.muscles_dict[s_leg][group]
                if len(ids) == 0:
                    return 0.0
                return -1.0 * np.sum(temp_mus_force[ids]) / np.sum(self.muscle_Fmax[s_leg][group])

            self.SENSOR_DATA[s_leg]["F_GLU"] = _group_force("GLU")
            self.SENSOR_DATA[s_leg]["F_VAS"] = _group_force("VAS")
            self.SENSOR_DATA[s_leg]["F_SOL"] = _group_force("SOL")
            self.SENSOR_DATA[s_leg]["F_GAS"] = _group_force("GAS")
            self.SENSOR_DATA[s_leg]["F_HAM"] = _group_force("HAM")
            if self.mode == "3D":
                self.SENSOR_DATA[s_leg]["F_HAB"] = _group_force("HAB")
            self.SENSOR_DATA[s_leg]["F_FDL"] = _group_force("FDL")

        # return sensor_data

    def flagExo(self, isOn=True):
        self.isExoOn = isOn

    # ----- Training functions -----
    def run_reflex_step_Cost(self):
        """
        Lightweight function that only collects variables for the Cost function
        Collects for both Effort and Kinematics cost. Calculations are based on arguments in the CMA-ES section
        """
        # Returns : Cost_dict, done_flag, current_sim_time
        is_done = False

        # out_dict = self.get_sensor_data()
        # new_act = self.reflex2mujoco(self.update(out_dict))
        self.get_sensor_data()
        new_act = self.reflex2mujoco(self.update(self.SENSOR_DATA))

        if self.isExoOn and self.exo_bool:  # Check both flags
            r_vgrf = self.SENSOR_DATA["r_leg"]["load_ipsi"]
            l_vgrf = self.SENSOR_DATA["l_leg"]["load_ipsi"]

            r_torque = self.ExoCtrl_R.update(r_vgrf)
            l_torque = self.ExoCtrl_L.update(l_vgrf)

            r_ctrl = -1 * r_torque / self.env.sim.model.actuator("Exo_R").gainprm[0]
            l_ctrl = -1 * l_torque / self.env.sim.model.actuator("Exo_L").gainprm[0]

            new_act[self.torque_dict["Exo_R"]] = r_ctrl
            new_act[self.torque_dict["Exo_L"]] = l_ctrl
        else:
            new_act[self.torque_dict["Exo_R"]] = 0
            new_act[self.torque_dict["Exo_L"]] = 0

        self._apply_prosthesis(new_act)

        self._step_env(new_act)
        self._apply_rom_clamp()

        self.update_footstep()

        # Have to collect observations after step, otherwise brain cmd would not have any values
        out_cost = self.collectCost()

        body_xquat = self.env.sim.data.body("pelvis").xquat.copy()

        # torso_euler = self.get_intrinsic_EulerXYZ(self.env.sim.data.body('torso').xquat.copy())

        # Roll, Pitch, Yaw
        pelvis_euler = self.get_intrinsic_EulerXYZ(body_xquat)

        # print('Pelvis height - ', self.env.sim.data.get_body_xpos('pelvis')[2])
        # Check if the simulation is still alive (height of pelvs still above threshold, has not fallen down yet)
        if (
            self.env.sim.data.body("pelvis").xpos[2] < 0.65
        ):  # (Emprical testing) Even for very bent knee walking, height of pelvis is about 0.78
            # print('Pelvis height - ', self.env.sim.data.get_body_xpos('pelvis')[2])
            is_done = True
        if pelvis_euler[1] < np.deg2rad(-60) or pelvis_euler[1] > np.deg2rad(60):
            # Punish for too much pitch of pelvis
            is_done = True

        return [out_cost, np.round(self.env.sim.data.time, 2), is_done]
        # return [ out_cost, np.round(self.env.sim.data.time,2), is_done, r_torque, l_torque]

    def collectCost(self):
        """
        Lightweight function that only collects variables for the Cost function (Kinematic and Effort)
        """
        # For the sake of maintanability, the two separate functions were combined together.

        cost_dict = {}

        cost_dict["const"] = 1000
        cost_dict["sim_time"] = np.round(self.env.sim.data.time, 4)
        cost_dict["mass"] = np.sum(self.env.sim.model.body_mass)
        cost_dict["pelvis_dist"] = np.array(
            (self.env.sim.data.body("pelvis").xpos[0].copy() - 0, np.abs(self.env.sim.data.body("pelvis").xpos[1].copy() - 0))
        )

        if self.footstep["new"]:
            cost_dict["new_step"] = 1
        else:
            cost_dict["new_step"] = 0

        body_xpos = self.env.sim.data.body("pelvis").xpos.copy()
        body_xquat = self.env.sim.data.body("pelvis").xquat.copy()
        world_com_xvel = self.env.sim.data.object_velocity("pelvis", "body", local_frame=False)[0].copy()

        pelvis_euler = self.get_intrinsic_EulerXYZ(body_xquat)
        # Calculating sagittal plane local coordinates
        dx_local, dy_local = self.rotate_frame(world_com_xvel[0], world_com_xvel[1], -1 * pelvis_euler[2])

        torso_euler = self.get_intrinsic_EulerXYZ(self.env.sim.data.body("torso").xquat.copy())
        torso_euler_vel = self.env.sim.data.object_velocity("torso", "body", local_frame=True)[1].copy()

        cost_dict["pelvis"] = {}

        cost_dict["pelvis"]["x_pos"] = body_xpos
        cost_dict["pelvis"]["theta_tgt"] = self.cp["r_leg"][
            "theta_tgt"
        ]  # Get theta_tgt from ReflexController, any leg will do, since they are the same
        cost_dict["pelvis"]["vel"] = np.array([dx_local, dy_local])  # Local coord (+ direction) [(Forward), (Leftward)]
        # Pelvis list (roll) and rotation (yaw) in degrees, for the 3D pelvis-orientation cost
        # (its constraint threshold is 20 deg). Both stay 0 with a planar root.
        cost_dict["pelvis"]["list"] = np.rad2deg(pelvis_euler[0])
        cost_dict["pelvis"]["rotation"] = np.rad2deg(pelvis_euler[2])

        cost_dict["torso"] = {}
        cost_dict["torso"]["pitch"] = torso_euler[1]  # Forward tilt (+), using torso tilt instead of pelvis
        cost_dict["torso"]["dpitch"] = (
            -1 * torso_euler_vel[1]
        )  # velocity about z-axis (z-axis points to the right of the model), forward (+)
        cost_dict["torso"]["roll_cost"] = torso_euler[0]  # Upright is 0
        cost_dict["torso"]["yaw_cost"] = torso_euler[
            2
        ]  # Forward is 0 (Dependent on current initial pose. Yaw is with ref to world frame)

        cost_dict["body"] = {}
        cost_dict["body"]["head_theta"] = self.get_intrinsic_EulerXYZ(self.env.sim.data.body("head").xquat.copy())[
            1
        ]  # Roll, Pitch, Yaw (Head tilt forward at rest: (+)11.4 deg (0.2 rad))
        cost_dict["body"]["lumbar_theta"] = torso_euler[1]

        cost_dict["body"]["pelvis_theta"] = pelvis_euler[1]

        temp_spinal_control_phase = copy.deepcopy(getattr(self.ReflexCtrl, "spinal_control_phase"))

        for s_leg in ["r_leg", "l_leg"]:
            knee_name, knee_k = self._knee_joint(s_leg[0])
            cost_dict[s_leg] = {}
            cost_dict[s_leg]["joint"] = {}
            cost_dict[s_leg]["joint"]["hip"] = np.pi - self.env.sim.data.joint(f"hip_flexion_{s_leg[0]}").qpos[0].copy()
            cost_dict[s_leg]["joint"]["knee"] = np.pi + knee_k * self.env.sim.data.joint(knee_name).qpos[0].copy()
            cost_dict[s_leg]["joint"]["ankle"] = 0.5 * np.pi - self._reflex_ankle_angle(s_leg[0])

            cost_dict[s_leg]["joint"]["hip_pos"] = self.env.sim.data.joint(f"hip_flexion_{s_leg[0]}").xanchor.copy()
            cost_dict[s_leg]["joint"]["knee_pos"] = self.env.sim.data.joint(knee_name).xanchor.copy()
            try:
                cost_dict[s_leg]["joint"]["ankle_pos"] = self.env.sim.data.joint(f"ankle_angle_{s_leg[0]}").xanchor.copy()
            except KeyError:
                pros_ankle, _ = self._pros_ankle_joints(s_leg[0])
                cost_dict[s_leg]["joint"]["ankle_pos"] = self.env.sim.data.joint(pros_ankle[0]).xanchor.copy()

            # Joint torque: https://github.com/google-deepmind/mujoco/issues/1095: data.joint("my_joint").qfrc_constraint + data.joint("my_joint").qfrc_smooth
            cost_dict[s_leg]["joint"]["knee_torque"] = knee_k * (
                self.env.sim.data.joint(knee_name).qfrc_constraint[0].copy()
                + self.env.sim.data.joint(knee_name).qfrc_smooth[0].copy()
            )
            cost_dict[s_leg]["joint"]["knee_limit_sens"] = self.env.sim.data.sensor(f"{s_leg[0]}_knee_sensor").data[0].copy()
            cost_dict[s_leg]["joint"]["hip_limit_sens"] = self.env.sim.data.sensor(f"{s_leg[0]}_hip_sensor").data[0].copy()
            cost_dict[s_leg]["joint"]["ankle_limit_sens"] = self.env.sim.data.sensor(f"{s_leg[0]}_ankle_sensor").data[0].copy()

            # # Torque: (-) overextension, (+) overflexion [provided angle at limits]
            # if cost_dict[s_leg]['joint']['knee'] >= np.deg2rad(181) and cost_dict[s_leg]['joint']['knee_torque'] <= 0:
            #     cost_dict[s_leg]['joint']['knee_overext_pain'] = np.abs(cost_dict[s_leg]['joint']['knee_torque'])
            # else:
            #     cost_dict[s_leg]['joint']['knee_overext_pain'] = 0

            if self.mode == "3D":
                cost_dict[s_leg]["joint"]["hip_add"] = (
                    self.env.sim.data.joint(f"hip_adduction_{s_leg[0]}").qpos[0].copy()
                ) + 0.5 * np.pi
                cost_dict[s_leg]["joint"]["hip_rot"] = self.env.sim.data.joint(f"hip_rotation_{s_leg[0]}").qpos[0].copy()
                # Joint angles (rad) for the 3D hip adduction and rotation costs.
                cost_dict[s_leg]["joint"]["hip_adduction"] = self.env.sim.data.joint(f"hip_adduction_{s_leg[0]}").qpos[0].copy()
                cost_dict[s_leg]["joint"]["hip_rotation"] = cost_dict[s_leg]["joint"]["hip_rot"]

            # Getting spinal phases for scruffing cost
            cost_dict[s_leg]["spinal_control_phase"] = temp_spinal_control_phase[s_leg]

        temp_right = self.env.sim.data.sensor("r_foot").data[0].copy() + self.env.sim.data.sensor("r_toes").data[0].copy()
        temp_left = self.env.sim.data.sensor("l_foot").data[0].copy() + self.env.sim.data.sensor("l_toes").data[0].copy()

        # Trying out contacts GRF
        # l_dict = self.getGRFFromContacts('floor', ['l_bofoot_col1', 'l_bofoot_col2', 'l_foot_col1', 'l_foot_col3', 'l_foot_col4'])
        # r_dict = self.getGRFFromContacts('floor', ['r_bofoot_col1', 'r_bofoot_col2', 'r_foot_col1', 'r_foot_col3', 'r_foot_col4'])
        # temp_right = np.sum([r_dict[key] for key in r_dict.keys()])
        # temp_left = np.sum([l_dict[key] for key in l_dict.keys()])

        # GRF, normalized by body weight (only legs for now)
        cost_dict["GRF"] = {}
        cost_dict["GRF"]["r_leg"] = temp_right / (np.sum(self.env.sim.model.body_mass) * 9.8)
        cost_dict["GRF"]["l_leg"] = temp_left / (np.sum(self.env.sim.model.body_mass) * 9.8)

        cost_dict["r_leg"]["contact_ipsi"] = 1 if cost_dict["GRF"]["r_leg"] > 0.1 else 0
        cost_dict["l_leg"]["contact_ipsi"] = 1 if cost_dict["GRF"]["l_leg"] > 0.1 else 0

        # Metabolic cost
        # ACT2 = 0
        # temp_leg = ['r_leg', 'l_leg']
        # temp_mus = ['HFL', 'GLU', 'HAM', 'RF', 'VAS', 'BFSH', 'GAS', 'SOL', 'TA']

        # if self.mode == '3D':
        #     temp_mus = ['HAB', 'HAD', 'HFL', 'GLU', 'HAM', 'RF', 'VAS', 'BFSH', 'GAS', 'SOL', 'TA']
        """
        Copy all muscles, cost function will filter out the ones it does not need
        """
        temp_act = self.env.sim.data.act.copy()
        # temp_vec = np.zeros(0)

        # for leg in temp_leg:
        #     for MUS in temp_mus:
        #         # np.sum used here because there are multiple muscles in each "bundle"
        #         #ACT2 += np.sum(np.square( temp_act[self.muscles_dict[leg][MUS]] ))
        #         temp_vec = np.concatenate([temp_vec, temp_act[self.muscles_dict[leg][MUS]]])

        cost_dict["mus_act"] = temp_act

        return cost_dict

    def update_footstep(self):

        # Getting only the heel contacts for new step detection
        r_contact = (
            True
            if (self.env.sim.data.sensor("r_foot").data[0].copy()) > 0.1 * (np.sum(self.env.sim.model.body_mass) * 9.8)
            else False
        )
        l_contact = (
            True
            if (self.env.sim.data.sensor("l_foot").data[0].copy()) > 0.1 * (np.sum(self.env.sim.model.body_mass) * 9.8)
            else False
        )

        self.footstep["new"] = False
        if (not self.footstep["r_contact"] and r_contact) or (not self.footstep["l_contact"] and l_contact):
            self.footstep["new"] = True
            self.footstep["n"] += 1

        self.footstep["r_contact"] = r_contact
        self.footstep["l_contact"] = l_contact

    # ----- Environment interaction functions -----
    def reflex2mujoco(self, output):

        mus_stim = np.zeros((self.action_space,))
        mus_stim[:] = 0.01  # Set unused muscles to 0.

        if self.mode == "3D":
            temp_mus = ["HAB", "HAD", "HFL", "GLU", "HAM", "RF", "VAS", "BFSH", "GAS", "SOL", "TA", "FDL", "EDL"]
        else:
            # 2D mode
            temp_mus = ["HFL", "GLU", "HAM", "RF", "VAS", "BFSH", "GAS", "SOL", "TA", "FDL", "EDL"]

        legs = ["r_leg", "l_leg"]
        # musc_idx = self.muscles_dict['r_leg'].keys()

        for s_leg in legs:
            for musc in temp_mus:
                mus_stim[self.muscles_dict[s_leg][musc]] = output[s_leg][musc]

        # for tor in self.torque_dict['body'].keys():
        #     mus_stim[self.torque_dict['body'][tor]] = output['body'][tor]

        return mus_stim

    # ----- Initialization functions -----
    def set_init_pose(self, key_name="walk_left"):
        self.env.sim.data.qpos = self.env.sim.model.keyframe(key_name).qpos
        self.env.sim.data.qvel = self.env.sim.model.keyframe(key_name).qvel
        self.env.forward()

    def _reflex_ankle_angle(self, side):
        """Ankle angle for the reflex law: the biological ``ankle_angle_{side}``
        joint if present, else the prosthetic ankle.  A spring foot has a
        ``df_+pf_ankle_angle_{side}`` pair (their sum is the compound ankle angle);
        a powered ankle has one joint, read dorsiflexion positive like the
        biological ankle."""
        data = self.env.sim.data
        try:
            return data.joint(f"ankle_angle_{side}").qpos[0].copy()
        except KeyError:
            pass
        joints, sign = self._pros_ankle_joints(side)
        if len(joints) == 2:
            return data.joint(joints[0]).qpos[0] + data.joint(joints[1]).qpos[0]
        return sign * data.joint(joints[0]).qpos[0]

    def _pros_ankle_joints(self, side):
        """Prosthetic ankle joints of a side, and the sign that maps their qpos to
        the dorsiflexion-positive convention.  Resolves the assist_sim
        device-prefixed joint names once and caches them."""
        cache = getattr(self, "_pros_ankle_cache", None)
        if cache is None:
            cache = self._pros_ankle_cache = {}
        if side not in cache:
            model = self.env.sim.model
            names = [model.joint(i).name for i in range(model.njnt)]
            df = next((n for n in names if n.endswith(f"df_ankle_angle_{side}")), None)
            pf = next((n for n in names if n.endswith(f"pf_ankle_angle_{side}")), None)
            if df is not None and pf is not None:
                cache[side] = ((df, pf), 1.0)
            else:
                from ctrl_optim.ctrl.prosthetic.impedance_ctrl import joint_sign

                joint = next((n for n in names if n.endswith(f"ankle_angle_{side}")), None)
                if joint is None:
                    raise KeyError(f"no biological or prosthetic ankle joint on side {side!r}")
                cache[side] = ((joint,), joint_sign(model, joint, "ankle"))
        return cache[side]

    def _knee_joint(self, side):
        """Knee joint of a side and the factor that maps its qpos to the reflex knee
        coordinate (0 at full extension, negative in flexion; phi_knee = pi + it).
        This is the biological ``knee_angle_{side}`` with ``knee_sign``, else the
        prosthetic knee of a transfemoral device.  Cached per side."""
        cache = getattr(self, "_knee_cache", None)
        if cache is None:
            cache = self._knee_cache = {}
        if side not in cache:
            model = self.env.sim.model
            try:
                model.joint(f"knee_angle_{side}")
                cache[side] = (f"knee_angle_{side}", self.knee_sign)
            except KeyError:
                from ctrl_optim.ctrl.prosthetic.impedance_ctrl import joint_sign

                names = [model.joint(i).name for i in range(model.njnt)]
                joint = next((n for n in names if n.endswith(f"knee_angle_{side}")), None)
                if joint is None:
                    raise KeyError(f"no biological or prosthetic knee joint on side {side!r}")
                # joint_sign maps qpos to flexion positive; the reflex coordinate is minus flexion.
                cache[side] = (joint, -joint_sign(model, joint, "knee"))
        return cache[side]

    def _placement_body(self, side):
        """Foot-placement reference body for the reflex's alpha target: the
        biological ``talus_{side}`` if present, else the prosthetic foot -- the
        body the ``{side}_foot`` GRF sensor sits on -- for an amputated side.
        Device-agnostic (no hardcoded prosthetic body name).  Cached per side."""
        cache = getattr(self, "_placement_body_cache", None)
        if cache is None:
            cache = self._placement_body_cache = {}
        if side not in cache:
            model = self.env.sim.model
            try:
                model.body(f"talus_{side}")
                cache[side] = f"talus_{side}"
            except KeyError:
                sensor = model.sensor(f"{side}_foot")
                site_id = int(sensor.objid[0])
                cache[side] = model.body(int(model.site_bodyid[site_id])).name
        return cache[side]

    def adjust_initial_pose(self, joint_dict):
        """
        Function allows for additional adjustment of the joint angles from the pre-defined named poses
        """
        # Values in radians
        for joint_name in joint_dict["joint_angles"].keys():
            self.env.sim.data.joint(joint_name).qpos[0] = joint_dict["joint_angles"][joint_name]

        self.env.forward()

    # def get_pose_cmaes(self, jnt_params):

    #     pose_dict = {}
    #     pose_dict['pelvis_tz'] = jnt_params[self.pose_map['pelvis_tz']] *0.01 + 0.868 # *0.1 + 0.778
    #     pose_dict['pelvis_tilt'] = jnt_params[self.pose_map['pelvis_tilt']] *1*np.pi/180 + (-16*np.pi/180) # *2*np.pi/180 + (-17*np.pi/180)
    #     pose_dict['hip_flexion_r'] = jnt_params[self.pose_map['hip_flexion_r']] *5*np.pi/180 + (-15*np.pi/180)
    #     pose_dict['hip_flexion_l'] = jnt_params[self.pose_map['hip_flexion_l']] *5*np.pi/180 + (20*np.pi/180)
    #     pose_dict['knee_angle_r'] = jnt_params[self.pose_map['knee_angle_r']] *5*np.pi/180 + (-30*np.pi/180)
    #     pose_dict['knee_angle_l'] = jnt_params[self.pose_map['knee_angle_l']] *5*np.pi/180 + (-5*np.pi/180)
    #     pose_dict['ankle_angle_r'] = jnt_params[self.pose_map['ankle_angle_r']] *5*np.pi/180 + (-5*np.pi/180)
    #     pose_dict['ankle_angle_l'] = jnt_params[self.pose_map['ankle_angle_l']] *5*np.pi/180 + (-15*np.pi/180)

    #     if self.mode =='3D':
    #         pose_dict['hip_adduction_r'] = jnt_params[self.pose_map['hip_adduction_r']] *5*np.pi/180 + (-5*np.pi/180)
    #         pose_dict['hip_adduction_l'] = jnt_params[self.pose_map['hip_adduction_l']] *5*np.pi/180 + (-5*np.pi/180)
    #         pose_dict['hip_rotation_r'] = jnt_params[self.pose_map['hip_rotation_r']] *5*np.pi/180 + (-5*np.pi/180)
    #         pose_dict['hip_rotation_l'] = jnt_params[self.pose_map['hip_rotation_l']] *5*np.pi/180 + (-5*np.pi/180)

    #     pose_dict['vel_pelvis_tx'] = jnt_params[self.pose_map['vel_pelvis_tx']] *0.1 + 1.4 #*0.2 + 1.3

    #     return pose_dict

    def update_init_pose_param_cmaes(self, jnt_params):
        # Pelvis tilt, height (pelvis_ty)
        # hip, knee, ankle
        # forward velocity
        if self.mode == "2D" and len(jnt_params) != 8 + 18:  # 36
            raise Exception(f"2D mode: Wrong number of pose params. Should be {8 + 18}")

        if self.mode == "3D" and len(jnt_params) != 12 + 22 + len(self.mus_len_key):  # 46
            raise Exception(f"3D mode: Wrong number of pose params. Should be {12 + 22 + len(self.mus_len_key)}")

        # mus_len_param = jnt_params[-len(self.mus_len_key)::]

        # for mus_key in self.mus_len_key:
        #     self.MUS_LENRANGE[mus_key] = mus_len_param[self.mus_len_map[mus_key]]
        # self.DEFAULT_INIT_MUSC[self.mode] = {}

        # Adjusted such that joint angles add up to the initial defined pose
        # Angles are in the Mujoco convention

        self.JNT_OPTIM["joint_angles"] = {}
        if self.init_pose == "walk_left":
            self.JNT_OPTIM["joint_angles"]["hip_flexion_r"] = jnt_params[self.pose_map["hip_flexion_r"]] * 5 * np.pi / 180 + (
                -15 * np.pi / 180
            )
            self.JNT_OPTIM["joint_angles"]["hip_flexion_l"] = jnt_params[self.pose_map["hip_flexion_l"]] * 5 * np.pi / 180 + (
                20 * np.pi / 180
            )
            self.JNT_OPTIM["joint_angles"]["knee_angle_r"] = jnt_params[self.pose_map["knee_angle_r"]] * 5 * np.pi / 180 + (
                -30 * np.pi / 180
            )
            self.JNT_OPTIM["joint_angles"]["knee_angle_l"] = jnt_params[self.pose_map["knee_angle_l"]] * 5 * np.pi / 180 + (
                -10 * np.pi / 180
            )
            self.JNT_OPTIM["joint_angles"]["ankle_angle_r"] = jnt_params[self.pose_map["ankle_angle_r"]] * 5 * np.pi / 180 + (
                -5 * np.pi / 180
            )
            self.JNT_OPTIM["joint_angles"]["ankle_angle_l"] = jnt_params[self.pose_map["ankle_angle_l"]] * 5 * np.pi / 180 + (
                -8 * np.pi / 180
            )
        elif self.init_pose == "walk_right":
            self.JNT_OPTIM["joint_angles"]["hip_flexion_r"] = jnt_params[self.pose_map["hip_flexion_r"]] * 5 * np.pi / 180 + (
                20 * np.pi / 180
            )
            self.JNT_OPTIM["joint_angles"]["hip_flexion_l"] = jnt_params[self.pose_map["hip_flexion_l"]] * 5 * np.pi / 180 + (
                -15 * np.pi / 180
            )
            self.JNT_OPTIM["joint_angles"]["knee_angle_r"] = jnt_params[self.pose_map["knee_angle_r"]] * 5 * np.pi / 180 + (
                -10 * np.pi / 180
            )
            self.JNT_OPTIM["joint_angles"]["knee_angle_l"] = jnt_params[self.pose_map["knee_angle_l"]] * 5 * np.pi / 180 + (
                -30 * np.pi / 180
            )
            self.JNT_OPTIM["joint_angles"]["ankle_angle_r"] = jnt_params[self.pose_map["ankle_angle_r"]] * 5 * np.pi / 180 + (
                -8 * np.pi / 180
            )
            self.JNT_OPTIM["joint_angles"]["ankle_angle_l"] = jnt_params[self.pose_map["ankle_angle_l"]] * 5 * np.pi / 180 + (
                -5 * np.pi / 180
            )

        if self.mode == "3D":
            self.JNT_OPTIM["joint_angles"]["hip_adduction_r"] = jnt_params[
                self.pose_map["hip_adduction_r"]
            ] * 5 * np.pi / 180 + (-5 * np.pi / 180)
            self.JNT_OPTIM["joint_angles"]["hip_adduction_l"] = jnt_params[
                self.pose_map["hip_adduction_l"]
            ] * 5 * np.pi / 180 + (-5 * np.pi / 180)
            self.JNT_OPTIM["joint_angles"]["hip_rotation_r"] = jnt_params[self.pose_map["hip_rotation_r"]] * 5 * np.pi / 180 + (
                -5 * np.pi / 180
            )
            self.JNT_OPTIM["joint_angles"]["hip_rotation_l"] = jnt_params[self.pose_map["hip_rotation_l"]] * 5 * np.pi / 180 + (
                -5 * np.pi / 180
            )

        if self.mode == "2D":
            self.JNT_OPTIM["joint_angles"]["pelvis_tilt"] = jnt_params[self.pose_map["pelvis_tilt"]] * 1 * np.pi / 180 + (
                -16 * np.pi / 180
            )  # *2*np.pi/180 + (-17*np.pi/180)
            # self.JNT_OPTIM['joint_angles']['lumbar_flexion'] = jnt_params[self.pose_map['lumbar_flexion']] *5*np.pi/180 +(-5)*np.pi/180 # Making head angle to be ~12 deg (default rest pos)

        # Initial muscle activations from the pose block's activation tail.  This
        # applies in both 2D and 3D: the tail follows the joint/velocity pose
        # params (8 in 2D, 12 in 3D), and 3D carries four extra entries for the
        # HAB/HAD groups (18 -> 22).  The map is keyed like "GLU_r" -> r_leg/GLU.
        act_start = 12 if self.mode == "3D" else 8
        act_n = 22 if self.mode == "3D" else 18
        act_params = jnt_params[act_start : act_start + act_n]

        self.DEFAULT_INIT_MUSC["r_leg"] = {}
        self.DEFAULT_INIT_MUSC["l_leg"] = {}
        for musc in self.init_act_key[:act_n]:
            self.DEFAULT_INIT_MUSC[f"{musc[-1]}_leg"][f"{musc[0:-2]}"] = act_params[self.init_act_map[musc]] * 0.01

        self.JNT_OPTIM["model_vel"] = {}
        self.JNT_OPTIM["model_vel"]["vel_pelvis_tx"] = jnt_params[self.pose_map["vel_pelvis_tx"]] * 0.1 + 1.4  # *0.2 + 1.3

    def adjust_initial_pose_cmaes(self):

        # Values in radians
        for joint_name in self.JNT_OPTIM["joint_angles"].keys():
            value = self.JNT_OPTIM["joint_angles"][joint_name]
            if "knee_angle" in joint_name:
                value *= self.knee_sign  # 80-muscle model uses positive knee flexion
            try:
                self.env.sim.data.joint(joint_name).qpos[0] = value
            except KeyError:
                pass  # joint amputated away (e.g. ankle_angle_r on a prosthetic side)

        for vel in self.JNT_OPTIM["model_vel"].keys():
            tmp_var = vel.split("_")
            joint_name = f"{tmp_var[1]}_{tmp_var[2]}"  # e.g. "pelvis_tx"
            value = self.JNT_OPTIM["model_vel"][vel]
            try:
                self.env.sim.data.joint(joint_name).qvel[0] = value
            except KeyError:
                # Freejoint-root model (3D myolegs26 / myolegs): there is no planar
                # pelvis_tx slide joint; the forward velocity is the root free
                # joint's global-x linear DOF (qvel index 0, root joint is first).
                self.env.sim.data.qvel[0] = value
        # Run forward() after modifying and joint angles or velocities

        self.env.sim.data.act[:] = 0.01

        for leg in ["r_leg", "l_leg"]:
            for musc in self.DEFAULT_INIT_MUSC[leg].keys():
                self.env.sim.data.act[self.muscles_dict[leg][musc]] = self.DEFAULT_INIT_MUSC[leg][musc]

        # Scale muscle lengthrange
        # Muscles are symmetrical, hence the update to both legs at the same time
        # for mus_key in self.MUS_LENRANGE.keys():
        # print(f"Mus: {mus_key},  Original length range: {self.env.sim.model.actuator(f'{mus_key[0:-2]}_l').lengthrange}")
        # print(f"Mus: {mus_key}, Original length range: {self.env.sim.model.actuator(f'{mus_key[0:-2]}_r').lengthrange}")
        #  self.env.sim.model.actuator(f"{mus_key[0:-2]}_l").lengthrange[np.int64(mus_key[-1])] = self.MUS_LENRANGE_VAL[mus_key] * self.MUS_LENRANGE[mus_key]
        #  self.env.sim.model.actuator(f"{mus_key[0:-2]}_r").lengthrange[np.int64(mus_key[-1])] = self.MUS_LENRANGE_VAL[mus_key] * self.MUS_LENRANGE[mus_key]
        # print(f"Mus: {mus_key}, After length range: {self.env.sim.model.actuator(f'{mus_key[0:-2]}_l').lengthrange}")
        # print(f"Mus: {mus_key}, After length range: {self.env.sim.model.actuator(f'{mus_key[0:-2]}_r').lengthrange}")

        # Run forward() after modifying and joint angles or velocities
        self.env.sim.forward()

    def adjust_model_height(self):
        # Seat the model so its ground-contact reference rests on the floor
        # (height_offset).  The reference is wherever the foot GRF sensors sit:
        # a barefoot model reads them on calcn/toes, a shod device (Humotech,
        # STRIDE, ...) re-points them onto the shoe sole, an amputee model onto
        # the prosthetic foot.  Reading the sensor->site binding rather than a
        # hardcoded site name keeps seating device-agnostic and always consistent
        # with the load signal the reflex controller reads.  Cost is identical to
        # the old hardcoded-site lookup -- four site positions from the forward()
        # that already ran -- with no extra pass or collision detection.
        model, data = self.env.sim.model, self.env.sim.data
        site_zs = []
        for sensor_name in ("r_foot", "r_toes", "l_foot", "l_toes"):
            try:
                sensor = model.sensor(sensor_name)
            except KeyError:
                continue
            if sensor.objtype[0] != mujoco.mjtObj.mjOBJ_SITE:
                continue
            site_zs.append(float(data.site_xpos[int(sensor.objid[0])][2]))
        if not site_zs:
            raise KeyError(
                "adjust_model_height: none of the foot touch sensors "
                "(r_foot/r_toes/l_foot/l_toes) are bound to sites; no ground-contact "
                "reference to seat on."
            )
        temp_sens_height = min(site_zs)

        diff_height = self.height_offset - temp_sens_height
        # The reflex env is always composed with a planar root (named pelvis DOFs), so the
        # vertical DOF is pelvis_ty in both 2D and 3D. qpos[2] is the freejoint z only on the
        # RL build; writing it here shifted the 3D CO model sideways instead of seating it,
        # which left the 80-muscle myolegs feet ~7 cm off the ground (all foot GRF zero).
        self.env.sim.data.joint("pelvis_ty").qpos[0] += diff_height

        self.env.sim.forward()

    def check_pose_validity(self):
        """
        Function to check for if the pose is valid
        """
        is_valid = True

        # Check joint limits
        joints_vec = ["hip_flexion_r", "hip_flexion_l", "knee_angle_r", "knee_angle_l", "ankle_angle_r", "ankle_angle_l"]
        if self.mode == "3D":
            joints_vec = [
                "hip_flexion_r",
                "hip_flexion_l",
                "knee_angle_r",
                "knee_angle_l",
                "ankle_angle_r",
                "ankle_angle_l",
                "hip_adduction_r",
                "hip_adduction_l",
                "hip_rotation_r",
                "hip_rotation_l",
            ]

        for jnts in joints_vec:
            try:
                q = self.env.sim.data.joint(jnts).qpos[0].copy()
                jrange = self.env.sim.model.joint(jnts).range
            except KeyError:
                continue  # joint amputated away (prosthetic side); nothing to bound-check
            if not (q >= jrange[0] and q <= jrange[1]):
                is_valid = False
                return is_valid

        body_xquat = self.env.sim.data.body("pelvis").xquat.copy()
        pelvis_euler = self.get_intrinsic_EulerXYZ(body_xquat)

        # Should not start from a pelvis tilt position with too much
        # Forward tilt is (+) after using the function
        if pelvis_euler[1] < np.deg2rad(-45) or pelvis_euler[1] > np.deg2rad(45):
            # Punish for too much pitch of pelvis
            is_valid = False

        # Reject a pose only if a body has actually punched THROUGH the floor.
        # (Was `< 0.005`: requiring every body origin to clear the ground by 5 mm.
        # Too strict for composed models -- the foot/sole body origins legitimately
        # sit within a few mm of the ground after seating, so even a valid barefoot
        # stand failed.  A small negative tolerance flags real penetration while
        # letting the feet rest on the surface.)
        # A body excluded from contact with the world cannot touch the floor, so it is not checked
        # (UTAnkleExo_L2's foot part, whose frame origin is on its lower edge, below the sole).
        if np.any((self.env.sim.data.xpos[self._floor_checked_bodies(), 2]) - self.height_offset < -0.005):
            is_valid = False

        # Ensure at least 1 foot is on the ground
        # Foot sensor positions have negative height, so not that informative to check them. Checking the vertical GRF is better
        foot_sens = ["l_foot", "r_foot", "l_toes", "r_toes"]
        grf_values = []
        for sens in foot_sens:
            grf_values.append(self.env.sim.data.sensor(sens).data[0].copy() / (np.sum(self.env.sim.model.body_mass) * 9.8))

        if not np.any(np.array(grf_values) > 0.1):  # and ( np.any(np.array(grf_values)[[1,3]] <= 0) ):
            # print(f"L foot: {np.array(grf_values)[[0,2]]}")
            # print(f"R foot: {np.array(grf_values)[[1,3]]}")
            # print('No GRF contact')
            is_valid = False

        # if np.any(np.array(sens_site) < -0.01): # Touch sensors need to penetrate the ground to get values, so give a little buffer
        #    is_valid = False

        if self.exo_bool:
            is_valid = is_valid and self.ExoCtrl_R.check_spline_validity()[0] and self.ExoCtrl_L.check_spline_validity()[0]
            # print(f"Exo_R_spline: {self.ExoCtrl_R.check_spline_validity()}")
        return is_valid

    def init_musc_state(self):
        # Initialize activation states of all muscles, otherwise some force feedback mechanisms would not work
        # if self.init_pose == 'walk_left':
        #     musc_side = 'l'
        # elif self.init_pose == 'walk_right':
        #     musc_side = 'r'

        self.env.sim.data.act[:] = 0.01

        for musc in self.DEFAULT_INIT_MUSC[self.mode].keys():
            self.env.sim.data.act[self.env.sim.data.actuator(musc).id] = self.DEFAULT_INIT_MUSC[self.mode][musc]

        self.env.sim.forward()

    def _set_torque_act(self):
        """Map the Exo actuator IDs to torque_dict.

        If the current MuJoCo model does not contain exoskeleton actuators
        (e.g.
        when running the barefoot model with ``--ExoOn 0``), attempting to
        look them up will raise a ``KeyError``.  In that case we register
        an empty index list so that later numpy assignments like

        ``new_act[self.torque_dict['Exo_R']] = 0``

        become harmless no-ops instead of crashing.
        """

        try:
            exo_r = [self.env.sim.model.actuator("Exo_R").id]
            exo_l = [self.env.sim.model.actuator("Exo_L").id]
        except KeyError:
            # No exoskeleton actuators present in the model
            exo_r, exo_l = [], []

        self.torque_dict["Exo_R"] = exo_r
        self.torque_dict["Exo_L"] = exo_l

    def _set_muscle_groups(self):
        # Muscle-group -> actuator-name map, per muscle model.  The reflex law
        # drives 13 groups; the 22/26 models use lumped muscles (one actuator per
        # group), while the 80-muscle model splits them, so a group maps to
        # several actuators.  Names are right-side; the left side swaps the
        # trailing "_r" for "_l".  HAB/HAD are only consumed in 3D.
        if self.leg_model == "80":
            group_names = {
                "GLU": ["glmax1_r", "glmax2_r", "glmax3_r"],
                "HAM": ["bflh_r", "semimem_r", "semiten_r"],
                "BFSH": ["bfsh_r"],
                "GAS": ["gasmed_r", "gaslat_r"],
                "SOL": ["soleus_r"],
                "HFL": ["psoas_r", "iliacus_r"],
                "RF": ["recfem_r"],
                "VAS": ["vasint_r", "vaslat_r", "vasmed_r"],
                "TA": ["tibant_r"],
                "FDL": ["fdl_r", "fhl_r"],
                "EDL": ["edl_r", "ehl_r"],
                "HAB": ["glmed1_r", "glmed2_r", "glmed3_r", "glmin1_r", "glmin2_r", "glmin3_r"],
                "HAD": ["addbrev_r", "addlong_r", "addmagDist_r", "addmagIsch_r", "addmagMid_r", "addmagProx_r", "grac_r"],
            }
        else:
            group_names = {
                "GLU": ["glutmax_r"],
                "HAM": ["hamstrings_r"],
                "BFSH": ["bifemsh_r"],
                "GAS": ["gastroc_r"],
                "SOL": ["soleus_r"],
                "HFL": ["iliopsoas_r"],
                "RF": ["rectfem_r"],
                "VAS": ["vasti_r"],
                "TA": ["tibant_r"],
                "FDL": ["fdl_r"],
                "EDL": ["edl_r"],
                "HAB": ["abd_r"],
                "HAD": ["add_r"],
            }

        group_order = ["GLU", "HAM", "BFSH", "GAS", "SOL", "HFL", "RF", "VAS", "TA", "FDL", "EDL"]
        if self.mode == "3D":
            group_order = ["HAB", "HAD"] + group_order

        for leg, sfx in (("r_leg", "_r"), ("l_leg", "_l")):
            self.muscles_dict[leg] = {}
            self.muscle_labels[leg] = {}
            for group in group_order:
                names = [name[:-2] + sfx for name in group_names[group]]
                ids, present = [], []
                for n in names:
                    try:
                        ids.append(self.env.sim.model.actuator(n).id)
                        present.append(n)
                    except KeyError:
                        pass  # actuator removed by an amputation device (amp models) -> group shrinks/empties
                self.muscles_dict[leg][group] = ids
                self.muscle_labels[leg][group] = present

        # --- Muscle normalizations ---

        # L0 calculations (https://github.com/deepmind/mujoco/issues/216)
        temp_L0 = (self.env.sim.model.actuator_lengthrange[:, 1] - self.env.sim.model.actuator_lengthrange[:, 0]) / (
            self.env.sim.model.actuator_gainprm[:, 1] - self.env.sim.model.actuator_gainprm[:, 0]
        )
        temp_LT = self.env.sim.model.actuator_lengthrange[:, 0] - (self.env.sim.model.actuator_gainprm[:, 0] * temp_L0)

        for leg in self.muscles_dict.keys():
            self.muscle_Fmax[leg] = {}
            self.muscle_L0[leg] = {}
            self.muscle_LT[leg] = {}
            for musc in self.muscles_dict[leg].keys():
                self.muscle_Fmax[leg][musc] = self.env.sim.model.actuator_gainprm[self.muscles_dict[leg][musc], 2].copy()
                self.muscle_L0[leg][musc] = temp_L0[self.muscles_dict[leg][musc]]
                self.muscle_LT[leg][musc] = temp_LT[self.muscles_dict[leg][musc]]

    # ----- Misc functions -----
    def get_joint_names(self):
        """
        Return a list of joint names according to the index ID of the joint angles
        """
        return [self.env.sim.model.joint(joint_id).name for joint_id in range(0, self.env.sim.model.njnt)]

    def get_actuator_names(self):
        """
        Return a list of actuator names according to the index ID of the actuators
        """
        return [self.env.sim.model.actuator(act_id).name for act_id in range(0, self.env.sim.model.na)]

    def get_intrinsic_EulerXYZ(self, q):
        w, x, y, z = q

        # Compute sin and cos values
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)

        # Roll (X-axis rotation)
        roll = np.arctan2(sinr_cosp, cosr_cosp)

        # Compute sin and cos values
        sinp = 2 * (w * y - z * x)

        # Pitch (Y-axis rotation)
        if abs(sinp) >= 1:
            # Use 90 degrees if out of range
            pitch = np.copysign(np.pi / 2, sinp)
        else:
            pitch = np.arcsin(sinp)

        # Compute sin and cos values
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)

        # Yaw (Z-axis rotation)
        yaw = np.arctan2(siny_cosp, cosy_cosp)

        return np.array([roll, pitch, yaw])

    def intrinsic_EulerXYZ_toQuat(self, roll, pitch, yaw):
        # Half angles
        half_roll = roll * 0.5
        half_pitch = pitch * 0.5
        half_yaw = yaw * 0.5

        # Compute sin and cos values for half angles
        sin_roll = np.sin(half_roll)
        cos_roll = np.cos(half_roll)
        sin_pitch = np.sin(half_pitch)
        cos_pitch = np.cos(half_pitch)
        sin_yaw = np.sin(half_yaw)
        cos_yaw = np.cos(half_yaw)

        # Compute quaternion
        w = cos_roll * cos_pitch * cos_yaw + sin_roll * sin_pitch * sin_yaw
        x = sin_roll * cos_pitch * cos_yaw - cos_roll * sin_pitch * sin_yaw
        y = cos_roll * sin_pitch * cos_yaw + sin_roll * cos_pitch * sin_yaw
        z = cos_roll * cos_pitch * sin_yaw - sin_roll * sin_pitch * cos_yaw

        return np.array([w, x, y, z])

    def _get_com_velocity(self):
        mass = np.expand_dims(self.sim.model.body_mass, -1)
        cvel = -self.sim.data.cvel
        return (np.sum(mass * cvel, 0) / np.sum(mass))[3:5]

    def _get_com(self):
        mass = np.expand_dims(self.sim.model.body_mass, -1)
        com = self.sim.data.xipos
        return np.sum(mass * com, 0) / np.sum(mass)

    def rotate_frame(self, x, y, theta):
        # print(theta)
        x_rot = np.cos(theta) * x - np.sin(theta) * y
        y_rot = np.sin(theta) * x + np.cos(theta) * y
        return x_rot, y_rot

    # ----- Internal plotting functions -----

    def get_full_plot_data(self):
        # Renamed from get_plot_data (Review 1): it collided with the list-based
        # get_plot_data(data_list) above (line ~429) and silently shadowed it, breaking
        # its caller. Distinct name here; CO author to confirm the intended wiring.
        plot_data = {}
        plot_data["mus_act"] = self.env.sim.data.act.copy()

        if self.footstep["new"]:
            plot_data["new_step"] = 1
        else:
            plot_data["new_step"] = 0

        plot_data["body"] = {}
        plot_data["r_leg"] = {}
        plot_data["l_leg"] = {}

        body_xquat = self.env.sim.data.body("pelvis").xquat.copy()
        body_xpos = self.env.sim.data.body("pelvis").xpos.copy()

        pelvis_euler = self.get_intrinsic_EulerXYZ(body_xquat)
        pelvis_euler_vel = self.env.sim.data.object_velocity("pelvis", "body", local_frame=True).copy()

        plot_data["body"]["pelvis_pos"] = body_xpos[0]  # Only distance
        plot_data["body"]["theta"] = pelvis_euler[1]  # Forward tilt (+) after conversion
        plot_data["body"]["dtheta"] = (
            -1 * pelvis_euler_vel[1][2]
        )  # velocity about z-axis (z-axis points to the right of the model), forward (-)
        plot_data["body"]["theta_f"] = pelvis_euler[0] - np.deg2rad(90)  # Right list (+), Left list (-)
        plot_data["body"]["dtheta_f"] = pelvis_euler_vel[1][0]  # Right list (+)

        # GRF from foot contact sensor values
        temp_right = self.env.sim.data.sensor("r_foot").data[0].copy() + self.env.sim.data.sensor("r_toes").data[0].copy()
        temp_left = self.env.sim.data.sensor("l_foot").data[0].copy() + self.env.sim.data.sensor("l_toes").data[0].copy()

        plot_data["r_leg"]["load_ipsi"] = temp_right / (np.sum(self.env.sim.model.body_mass) * 9.8)
        plot_data["l_leg"]["load_ipsi"] = temp_left / (np.sum(self.env.sim.model.body_mass) * 9.8)

        temp_supraspinal_command = copy.deepcopy(getattr(self.ReflexCtrl, "supraspinal_command"))
        temp_spinal_control_phase = copy.deepcopy(getattr(self.ReflexCtrl, "spinal_control_phase"))
        temp_moduleOutputs = copy.deepcopy(getattr(self.ReflexCtrl, "moduleOutputs"))

        for s_leg, s_legc in zip(["r_leg", "l_leg"], ["l_leg", "r_leg"]):
            # GRF data for spinal phrases
            plot_data[s_leg]["contact_ipsi"] = 1 if plot_data[s_leg]["load_ipsi"] > 0.1 else 0
            plot_data[s_leg]["contact_contra"] = 1 if plot_data[s_legc]["load_ipsi"] > 0.1 else 0
            plot_data[s_leg]["load_contra"] = plot_data[s_legc]["load_ipsi"]

            # Joint angles
            plot_data[s_leg]["joint"] = {}
            plot_data[s_leg]["joint"]["hip"] = np.pi - self.env.sim.data.joint(f"hip_flexion_{s_leg[0]}").qpos[0].copy()
            plot_data[s_leg]["joint"]["knee"] = np.pi + self.env.sim.data.joint(f"knee_angle_{s_leg[0]}").qpos[0].copy()
            plot_data[s_leg]["joint"]["ankle"] = 0.5 * np.pi - self.env.sim.data.joint(f"ankle_angle_{s_leg[0]}").qpos[0].copy()

            plot_data[s_leg]["d_joint"] = {}
            plot_data[s_leg]["d_joint"]["hip"] = self.env.sim.data.joint(f"hip_flexion_{s_leg[0]}").qvel[0].copy()
            plot_data[s_leg]["d_joint"]["knee"] = self.env.sim.data.joint(f"knee_angle_{s_leg[0]}").qvel[0].copy()
            plot_data[s_leg]["d_joint"]["ankle"] = self.env.sim.data.joint(f"ankle_angle_{s_leg[0]}").qvel[0].copy()

            plot_data[s_leg]["joint_torque"] = {}
            plot_data[s_leg]["joint_torque"]["hip"] = (
                self.env.sim.data.joint(f"hip_flexion_{s_leg[0]}").qfrc_constraint[0].copy()
                + self.env.sim.data.joint(f"hip_flexion_{s_leg[0]}").qfrc_smooth[0].copy()
            )
            plot_data[s_leg]["joint_torque"]["knee"] = (
                self.env.sim.data.joint(f"knee_angle_{s_leg[0]}").qfrc_constraint[0].copy()
                + self.env.sim.data.joint(f"knee_angle_{s_leg[0]}").qfrc_smooth[0].copy()
            )
            plot_data[s_leg]["joint_torque"]["ankle"] = (
                self.env.sim.data.joint(f"ankle_angle_{s_leg[0]}").qfrc_constraint[0].copy()
                + self.env.sim.data.joint(f"ankle_angle_{s_leg[0]}").qfrc_smooth[0].copy()
            )

            # Check sign - BODY FRAME ALPHA
            plot_data[s_leg]["alpha"] = plot_data[s_leg]["joint"]["hip"] - 0.5 * plot_data[s_leg]["joint"]["knee"]
            plot_data[s_leg]["dalpha"] = (
                -1 * plot_data[s_leg]["d_joint"]["hip"] - 0.5 * plot_data[s_leg]["d_joint"]["knee"]
            )  # Hip Flexion Vel (-) Only for dalpha calculations

            if self.mode == "3D":
                plot_data[s_leg]["alpha_f"] = (
                    self.env.sim.data.joint(f"hip_adduction_{s_leg[0]}").qpos[0].copy()
                ) + 0.5 * np.pi

            temp_mus_force = self.env.sim.data.actuator_force.copy()
            temp_mus_len = self.env.sim.data.actuator_length.copy()
            temp_mus_vel = self.env.sim.data.actuator_velocity.copy()

            temp_mus = ["HAB", "HAD", "HFL", "GLU", "HAM", "RF", "VAS", "BFSH", "GAS", "SOL", "TA"]

            for MUS in temp_mus:
                plot_data[s_leg][MUS] = {}
                plot_data[s_leg][MUS]["f"] = -1 * (
                    temp_mus_force[self.muscles_dict[s_leg][MUS]] / (self.muscle_Fmax[s_leg][MUS])
                )
                plot_data[s_leg][MUS]["l"] = (
                    temp_mus_len[self.muscles_dict[s_leg][MUS]] - self.muscle_LT[s_leg][MUS]
                ) / self.muscle_L0[s_leg][MUS]
                plot_data[s_leg][MUS]["v"] = temp_mus_vel[self.muscles_dict[s_leg][MUS]] / self.muscle_L0[s_leg][MUS]

                # Capturing non-normalized forces as well for comparison
                plot_data[s_leg][MUS]["nonNormalized_f"] = -1 * (temp_mus_force[self.muscles_dict[s_leg][MUS]])
                plot_data[s_leg][MUS]["fmax"] = self.muscle_Fmax[s_leg][MUS]
                plot_data[s_leg][MUS]["L0"] = self.muscle_L0[s_leg][MUS]

            plot_data[s_leg]["supraspinal_command"] = temp_supraspinal_command[s_leg]
            plot_data[s_leg]["spinal_control_phase"] = temp_spinal_control_phase[s_leg]
            plot_data[s_leg]["moduleOutputs"] = temp_moduleOutputs[s_leg]

        return plot_data
