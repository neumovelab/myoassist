import numpy as np
import os

os.environ["GIT_PYTHON_REFRESH"] = "quiet"
from myosuite.utils import gym
from myosuite.envs import env_base
from rl_train.envs.extensions import ExtraObservation, ExtraReward, load_extensions
from rl_train.train.train_configs.config import TrainSessionConfigBase
from rl_train.utils.data_types import DictionableDataclass
import collections
from enum import Enum


class MyoAssistLegBase(env_base.MujocoEnv):
    MYO_CREDIT = """\
    NeuMove MyoLegBase
    """

    # What the training code needs to know about an environment class. A subclass inherits both, so
    # registering it with gymnasium is enough to train it (see EnvironmentHandler.get_env_class).
    SESSION_CONFIG_TYPE = TrainSessionConfigBase
    # True if the policy also drives the device's actuators, which selects HumanExoActorCriticPolicy.
    DRIVES_DEVICE = False

    class VelocityMode(Enum):
        UNIFORM = 0
        SINUSOIDAL = 1
        STEP = 2
        # The target is read from a velocity map at the pelvis position (env_params.velocity_map).
        MAP = 3

    # The modes a training episode draws from when no velocity map is configured. Listed rather
    # than taken from the enum, so MAP does not join the draw and change every seed's episodes.
    RANDOM_VELOCITY_MODES = (VelocityMode.UNIFORM, VelocityMode.SINUSOIDAL, VelocityMode.STEP)

    JOINT_LIMIT_SENSOR_NAMES = [
        "r_knee_sensor",
        "l_knee_sensor",
        "r_hip_sensor",
        "l_hip_sensor",
        "r_ankle_sensor",
        "l_ankle_sensor",
        "r_mtp_sensor",
        "l_mtp_sensor",
    ]

    DEFAULT_OBS_KEYS = [
        "qpos",
        "qvel",
        "act",
        "sensor",
        "target_velocity",
    ]

    def __init__(self, model_path, obsd_model_path=None, seed=None, **kwargs):
        # EzPickle.__init__(**locals()) is capturing the input dictionary of the init method of this class.
        # In order to successfully capture all arguments we need to call gym.utils.EzPickle.__init__(**locals())
        # at the leaf level, when we do inheritance like we do here.
        # kwargs is needed at the top level to account for injection of __class__ keyword.
        # Also see: https://github.com/openai/gym/pull/1497
        gym.utils.EzPickle.__init__(self, model_path, obsd_model_path, seed, **kwargs)

        # This two step construction is required for pickling to work correctly. All arguments to all __init__
        # calls must be pickle friendly. Things like sim / sim_obsd are NOT pickle friendly. Therefore we
        # first construct the inheritance chain, which is just __init__ calls all the way down, with env_base
        # creating the sim / sim_obsd instances. Next we run through "setup"  which relies on sim / sim_obsd
        # created in __init__ to complete the setup.
        super().__init__(model_path=model_path, obsd_model_path=obsd_model_path, seed=seed, env_credits=self.MYO_CREDIT)
        self._setup(**kwargs)

    def _setup(self, *, env_params: TrainSessionConfigBase.EnvParams, **kwargs):

        self.is_evaluate_mode = kwargs.pop("is_evaluate_mode", False)

        self.sim.model.opt.timestep = 1 / env_params.physics_sim_framerate
        self._safe_height = env_params.safe_height

        self._min_target_velocity = env_params.min_target_velocity
        self._max_target_velocity = env_params.max_target_velocity
        self._min_target_velocity_period = env_params.min_target_velocity_period
        self._max_target_velocity_period = env_params.max_target_velocity_period
        self._target_velocity_map = None
        if env_params.velocity_map is not None:
            from rl_train.envs.target_velocity_map import TargetVelocityMap

            # The map sets the target everywhere, so a speed curriculum would have nothing to move.
            assert env_params.curriculum_start_velocity == 0.0, "velocity_map and curriculum_start_velocity both set the target"
            self._target_velocity_map = TargetVelocityMap(env_params.terrain, env_params.velocity_map)
            self._velocity_map_start_xy = self._keyframe_pelvis_xy()
        self._change_mode_and_target_velocity_randomly()

        self._step_count_per_episode = 0
        self.CUSTOM_MAX_EPISODE_STEPS = env_params.custom_max_episode_steps

        self._prev_muscle_activations_for_reward = None

        # Device (non-muscle) actuators, and the scale that turns each one's ctrl into a
        # dimensionless effort in [0, 1]. Identified by dynamics type rather than by index so
        # this holds for any composed model, and normalised per actuator because `ctrlrange`
        # is not comparable across devices: the ankle exos take [-1, 0], Hippo takes [-1, 1]
        # and STRIDE takes [0, 400] N. Penalising raw |ctrl| would therefore price STRIDE's
        # effort a few hundred times higher than Tutorial's and make one weight meaningless
        # across the device sweep.
        import mujoco

        device_ids = [i for i in range(self.sim.model.nu) if self.sim.model.actuator_dyntype[i] != mujoco.mjtDyn.mjDYN_MUSCLE]
        self._device_actuator_ids = np.asarray(device_ids, dtype=int)

        # Narrow what the policy may command on the device, before anything else reads
        # `ctrlrange`: myosuite maps the [-1, 1] action onto it, and the effort normaliser below
        # derives from it, so both follow from this one edit.
        #
        # Needed because a device actuator can overpower its own joint limit. `OpenSourceLeg_A_L1`
        # drives its ankle with 168 N*m into a joint with zero damping and zero armature: a limit
        # is a soft constraint whose stiffness scales with the DOF's effective inertia, and with
        # none the joint runs 4.3 rad past its own +-0.52 rad range and stays there. Measured on a
        # trained policy, the ankle sat outside its limits 92% of the time with the device on
        # against 31% with it off, and 31% is the same regime as the intact model's passive toe
        # joint. Capping the command is a workaround, not a fix -- the joint needs inertia, or the
        # device needs a control rate above this env's 30 Hz -- but it is the part that is ours.
        if device_ids and env_params.device_ctrl_scale != 1.0:
            assert 0.0 < env_params.device_ctrl_scale <= 1.0, (
                f"device_ctrl_scale must be in (0, 1]; got {env_params.device_ctrl_scale}"
            )
            self.sim.model.actuator_ctrlrange[self._device_actuator_ids] *= env_params.device_ctrl_scale

        # Which entries of `data.act` belong to muscles. Not every device leaves `act` to the
        # muscles alone: UTAnkleExo_L2's two actuators declare `filter` dynamics, so na is 24 for
        # a 22-muscle model and the last two entries are the device's filter states. Slicing them
        # out keeps the muscle activation penalty from also charging for device effort, which the
        # device term already prices.
        self._muscle_act_indices = np.asarray(
            [
                a
                for i in range(self.sim.model.nu)
                if self.sim.model.actuator_dyntype[i] == mujoco.mjtDyn.mjDYN_MUSCLE
                for a in range(
                    self.sim.model.actuator_actadr[i],
                    self.sim.model.actuator_actadr[i] + self.sim.model.actuator_actnum[i],
                )
                if self.sim.model.actuator_actadr[i] >= 0
            ],
            dtype=int,
        )
        if len(device_ids):
            ctrlrange = self.sim.model.actuator_ctrlrange[self._device_actuator_ids]
            self._device_ctrl_scale = np.max(np.abs(ctrlrange), axis=1)
            assert np.all(self._device_ctrl_scale > 0), (
                f"device actuator with a zero ctrlrange cannot be normalised: {ctrlrange.tolist()}"
            )

        self._enable_lumbar_joint = env_params.enable_lumbar_joint
        self._lumbar_joint_fixed_angle = env_params.lumbar_joint_fixed_angle
        self._lumbar_joint_damping_value = env_params.lumbar_joint_damping_value

        self._extra_observations = load_extensions(
            ExtraObservation, env_params.extra_observations, self.DEFAULT_OBS_KEYS + ["time"]
        )
        self.obs_entry_keys = self.DEFAULT_OBS_KEYS + [entry.name for entry in self._extra_observations]

        self.observation_joint_pos_keys = env_params.observation_joint_pos_keys
        self.observation_joint_vel_keys = env_params.observation_joint_vel_keys
        self.observation_joint_sensor_keys = env_params.observation_joint_sensor_keys
        # Joint-limit sensors: use the config list if provided, else the class default.
        self.joint_limit_sensor_keys = env_params.joint_limit_sensor_keys or self.JOINT_LIMIT_SENSOR_NAMES

        # Safely check whether the joint named "lumbar_extension" exists in the model.
        try:
            lumbar_joint_id = self.sim.model.joint("lumbar_extension").id  # Raises if joint is absent
            has_lumbar_extension = True
        except (KeyError, ValueError, TypeError):
            has_lumbar_extension = False

        if not self._enable_lumbar_joint:
            if "lumbar_extension" in self.observation_joint_pos_keys:
                self.observation_joint_pos_keys.remove("lumbar_extension")
            if "lumbar_extension" in self.observation_joint_vel_keys:
                self.observation_joint_vel_keys.remove("lumbar_extension")
            if has_lumbar_extension:
                # Fix the lumbar joint to a constant position and (optionally) remove it from observations
                self.sim.data.joint("lumbar_extension").qpos[0] = self._lumbar_joint_fixed_angle
                self.sim.model.jnt_range[lumbar_joint_id] = [
                    self._lumbar_joint_fixed_angle,
                    self._lumbar_joint_fixed_angle + 1e-6,
                ]

                # Adjust damping (whether the joint is fixed or not). lumbar_extension is a
                # hinge, so damping its first DOF covers the whole joint.
                dof_adr = self.sim.model.jnt_dofadr[lumbar_joint_id]
                self.sim.model.dof_damping[dof_adr] = self._lumbar_joint_damping_value
            else:
                self.sim.model.body("torso").quat = [1, 0, 0, self._lumbar_joint_fixed_angle]

        # phys: 1000hz
        # control 50hz : 50 * 20 = 1000hz
        # ref 50hz: 500hz 10skip: 20 * 500 / 1000

        frame_skip = env_params.physics_sim_framerate // env_params.control_framerate
        original_reward_dict = DictionableDataclass.to_dict(env_params.reward_keys_and_weights)
        self.rwd_keys_wt = {}
        for key, value in original_reward_dict.items():
            if isinstance(value, dict):
                weight_sum = sum(value.values())
                self.rwd_keys_wt[key] = weight_sum
            else:
                self.rwd_keys_wt[key] = value

        self._extra_rewards = load_extensions(
            ExtraReward, env_params.extra_rewards, [*self.rwd_keys_wt, "dense", "sparse", "solved", "done"]
        )
        self.rwd_keys_wt.update({term.name: term.weight for term in self._extra_rewards})

        # The weights as configured, so a curriculum can scale from them repeatedly rather than
        # compounding its own output.
        self._rwd_keys_wt_configured = dict(self.rwd_keys_wt)

        self._initialize_pose()

        # reward per step
        self._reset_heel_strike_buffer()
        self._reset_reward_per_step()
        self._reset_properties_per_step()

        # self.renderer = self.sim._create_renderer(self.sim)

        super()._setup(
            obs_keys=self.obs_entry_keys,
            weighted_reward_keys=self.rwd_keys_wt,
            frame_skip=frame_skip,
            **kwargs,
        )

        # Every observation entry is declared, by DEFAULT_OBS_KEYS or by the config, and computed.
        obs_dict_keys = list(self.get_obs_dict(self.sim).keys())
        assert set(self.obs_entry_keys + ["time"]) == set(obs_dict_keys), (
            f"declared observation entries {self.obs_entry_keys} != get_obs_dict keys {obs_dict_keys}"
        )
        actual_reward_keys = list(self.get_reward_dict(self.sim).keys())
        assert (set(list(self.rwd_keys_wt.keys()) + ["dense", "sparse", "solved", "done"])) == set(actual_reward_keys), (
            f"rwd_keys_wt != actual_reward_keys. rwd_keys_wt: {self.rwd_keys_wt}, actual_reward_keys keys: {actual_reward_keys}"
        )

        # The initial pose comes from the composed model's first keyframe. assist_sim extends
        # the human keyframes to cover the device DOFs, so the widths match nq/nv -- but not
        # every MSK ships keyframes at all (composed myolegs26 has nkey=0), and indexing [0]
        # on an empty keyframe array raises IndexError from deep inside _setup.
        assert self.sim.model.nkey > 0, (
            "Composed model has no keyframes (nkey=0), so there is no initial pose to load. "
            "Keyframes come from the MSK model; myolegs22 ships 5, myolegs26 ships none."
        )
        self.init_qpos[:] = self.sim.model.key_qpos[0]
        self.init_qvel[:] = self.sim.model.key_qvel[0]

        # Hide the geom groups the config names, and nothing else. Rendering only -- alpha does
        # not enter contact, mass or constraint computation.
        for group in env_params.hidden_geom_groups:
            self.sim.model.geom_rgba[np.where(self.sim.model.geom_group == group), 3] = 0

        # Terrain is baked into the composed model via
        # myoassist_utils.compose.compose_env_model(terrain=...); there is no
        # runtime heightfield manipulation here (the old HfieldManager path was
        # retired in A4). A flat default ground is used when EnvParams.terrain is
        # None; non-flat terrain selection is a terrains JSON config path.

        observation, _reward, done, *_, _info = self.step(np.zeros(self.sim.model.nu))
        # if qpos set to all zero, joint looks weird, 30 steps will make it normal
        for _ in range(30):
            super().step(a=np.zeros(self.sim.model.nu))

    # override from MujocoEnv
    def get_obs_dict(self, sim):
        # TODO observation - tx exclude
        obs_dict = {}
        obs_dict["time"] = np.array(
            [sim.data.time]
        )  # they use time separately like t, obs = self.obsdict2obsvec(self.obs_dict, self.obs_keys)

        qpos = []
        for key in self.observation_joint_pos_keys:
            qpos.append(sim.data.joint(f"{key}").qpos[0].copy())
        qvel = []
        for key in self.observation_joint_vel_keys:
            qvel.append(sim.data.joint(f"{key}").qvel[0].copy())
        obs_dict["qpos"] = np.array(qpos)  # 7 + 1 elements
        obs_dict["qvel"] = np.array(qvel)  # 7 + 2 elements
        if sim.model.na > 0:
            # BaseV0 Add the key like this: obs_keys.append("act")
            # Muscle activations only, so the observation layout does not depend on the device.
            # A device actuator with its own dynamics contributes to `data.act` -- UTAnkleExo_L2
            # makes na 24 on a 22-muscle model -- which would lengthen this block to 24 and shift
            # every later index. Every config addresses observations by absolute index, so that
            # silently repoints the sub-policies: the exo net asking for sensors at [39..43) would
            # read two device activation states and only two of the four foot contacts. The
            # device's internal filter state is therefore not observed, which is the same choice
            # already made for every zero-dynamics device.
            obs_dict["act"] = sim.data.act[self._muscle_act_indices].copy()
        obs_dict["sensor"] = []
        for key in self.observation_joint_sensor_keys:
            sensor_data = sim.data.sensor(f"{key}").data.copy()
            if "foot" in key or "toes" in key:
                model_mass = np.sum(self.sim.model.body_mass)
                sensor_data = sensor_data / (model_mass * 9.81)
            obs_dict["sensor"].extend(sensor_data)
        obs_dict["sensor"] = np.array(obs_dict["sensor"])

        obs_dict["target_velocity"] = np.array([self._target_velocity])

        # After the default entries, so the indices of net_indexing_info keep their meaning.
        for entry in self._extra_observations:
            obs_dict[entry.name] = entry(self)

        return obs_dict

    def _calculate_reward_per_step(self, obs_dict, muscle_activations):
        self._footstep_delta_time += self.dt
        self._delta_velocity_sum += self.dt * (self.sim.data.joint("pelvis_tx").qvel[0].copy() - self._target_velocity)
        self._activation_square_sum += np.sum(np.square(muscle_activations)) * self.dt

        time_passed = self.sim.data.time - self._prev_step_time
        if self._detect_heel_strike() and time_passed > 0:
            self.reward_muscle_activation_penalty_per_step = self.dt * (-self._activation_square_sum)
            leg_length = 1  # see https://github.com/stanfordnmbl/osim-rl/blob/master/osim/env/osim.py
            self.reward_average_velocity_per_step = self.dt * (-np.abs(self._delta_velocity_sum)) / leg_length
            self.reward_footstep_delta_time = self.dt * self._footstep_delta_time

            self._reset_properties_per_step()
        else:
            pass
            # reward_muscle_activation_penalty_per_step = 0.0
            # reward_average_velocity_per_step = 0.0
            # reward_footstep_delta_time = 0.0
        reward_per_steps = {
            "muscle_activation_penalty_per_step": float(self.reward_muscle_activation_penalty_per_step),
            "average_velocity_per_step": float(self.reward_average_velocity_per_step),
            "footstep_delta_time": float(self.reward_footstep_delta_time),
        }
        info = {}
        return reward_per_steps, info

    def _calculate_base_reward(self, obs_dict):
        model_mass = np.sum(self.sim.model.body_mass)
        # print(f"DEBUG:: model_mass: {model_mass}")
        model_weight = model_mass * 9.81  # in Newtons

        forward_reward = self.dt * np.exp(
            -5 * np.square(self.sim.data.joint("pelvis_tx").qvel[0].copy() - self._target_velocity)
        )

        muscle_activations = self._get_muscle_activation()
        # Squared, not linear. A linear cost prices a unit of activation the same wherever it
        # occurs, so replacing 0.1 of activation in early stance is worth exactly as much as
        # replacing 0.1 at push-off; squaring makes the marginal cost 2a, so reducing an
        # already-small activation buys almost nothing. Measured on the 30M runs, the
        # plantarflexors sit at ~0.085 per muscle in early stance against ~0.32 at push-off, so
        # squaring values a saving at push-off about 3.7x more highly. That matters here because
        # the exo's second burst lands in early stance, where a linear cost happily pays for it.
        # Squared effort is also the usual form for a metabolic-like cost, since metabolic rate
        # is supralinear in activation, and it matches this file's own per-step term
        # (`_activation_square_sum`), which has always used squares.
        muscle_activation_penalty = -self.dt * np.mean(np.square(muscle_activations))

        # Same form as the muscle term -- dt times the mean effort, negated -- so the two
        # weights are directly comparable. Without it the device's torque is free while muscle
        # effort is not, and the policy has no reason to stop adding assistance wherever it
        # helps even marginally; the measured signature of that is exo torque in early stance,
        # outside any window where a plantarflexion assist is physiological.
        exo_activation_penalty = -self.dt * self._get_device_effort()

        joint_constraint_force_penalty = -self.dt * self._get_max_joint_constraint_force() / (model_weight)

        # TODO: take off muscle activation penalty from imitation rewards
        reward_per_steps, info = self._calculate_reward_per_step(obs_dict, muscle_activations)

        if self._prev_muscle_activations_for_reward is not None:
            muscle_activation_diff_penalty = self.dt * np.mean(
                np.exp(-4 * np.square(self._prev_muscle_activations_for_reward - muscle_activations))
            )
        else:
            muscle_activation_diff_penalty = 0
        self._prev_muscle_activations_for_reward = muscle_activations

        normalized_foot_force_sum = (np.abs(self._get_foot_force("r")) + np.abs(self._get_foot_force("l"))) / model_weight
        # print(f"DEBUG:: normalized_foot_force_sum: {normalized_foot_force_sum}")
        # e^(-max(0, f/w - 1))
        # foot_force_penalty = self.dt * np.exp(-np.maximum(0, normalized_foot_force_sum - 1))
        foot_force_penalty = -self.dt * max(0, normalized_foot_force_sum - 1.2)
        # print(f"DEBUG:: foot_force_penalty: {foot_force_penalty}")

        base_reward = {
            "forward_reward": forward_reward,
            "muscle_activation_penalty": muscle_activation_penalty,
            "exo_activation_penalty": exo_activation_penalty,
            "muscle_activation_diff_penalty": muscle_activation_diff_penalty,
            "foot_force_penalty": foot_force_penalty,
            "joint_constraint_force_penalty": joint_constraint_force_penalty,
        }
        # Update base_reward with reward_per_steps
        base_reward.update(reward_per_steps)
        base_reward.update({term.name: term(self) for term in self._extra_rewards})

        info = {
            "muscle_activations": muscle_activations,
        }
        return base_reward, info

    # override from MujocoEnv
    def get_reward_dict(self, obs_dict):

        base_reward, info = self._calculate_base_reward(obs_dict)

        # Automatically add all base_reward items to rwd_dict
        rwd_dict = collections.OrderedDict((key, base_reward[key]) for key in base_reward)

        # Add additional fixed keys
        rwd_dict.update(
            {
                "sparse": 0,
                "solved": False,
                "done": self._get_done(),  # env will use this to determine if the episode is over (see _forward in env_base.py)
            }
        )
        # rwd_keys_wt: from MujocoEnv
        rwd_dict["dense"] = np.sum([wt * rwd_dict[key] for key, wt in self.rwd_keys_wt.items()], axis=0)
        return rwd_dict

    def step(self, a, **kwargs):
        self._modulate_target_velocity()
        next_obs, reward, terminated, truncated, info = super().step(a, **kwargs)
        self._step_count_per_episode += 1
        is_over_time_limit = self._step_count_per_episode >= self.CUSTOM_MAX_EPISODE_STEPS

        return (next_obs, reward, terminated, truncated or is_over_time_limit, info)

    def just_forward(self):
        self.sim.forward()

    def set_target_velocity_mode_manually(
        self,
        mode: VelocityMode,
        starting_phase: float,
        initial_target_velocity: float,
        min_target_velocity: float,
        max_target_velocity: float,
        target_velocity_period: float = None,
    ):
        self._velocity_mode_for_this_episode = mode
        self._starting_phase = starting_phase
        if mode == MyoAssistLegBase.VelocityMode.SINUSOIDAL and target_velocity_period is None:
            raise ValueError("target_velocity_period must be provided for sinusoidal mode")
        if mode == MyoAssistLegBase.VelocityMode.MAP:
            assert self._target_velocity_map is not None, "VelocityMode.MAP needs env_params.velocity_map"
        self._target_velocity_period = target_velocity_period
        # self._modulate_target_velocity()
        self._initial_target_velocity = initial_target_velocity
        self._target_velocity = initial_target_velocity
        self._prev_step_changed_time = self.sim.data.time

        self._min_target_velocity = min_target_velocity
        self._max_target_velocity = max_target_velocity

    def set_reward_weight_scales(self, scales: dict):
        """Scale reward weights mid-run, relative to what the config declared.

        `rwd_keys_wt` is what `get_reward_dict` multiplies each term by to form `dense`, so this
        is the structure a reward curriculum has to move. Scales are applied to the configured
        values rather than to the current ones, so repeated calls do not compound.

        Note this deliberately leaves `_reward_keys_and_weights` alone: the per-joint imitation
        weights still shape which joint matters relative to which, and the out-of-trajectory
        check still reads its key list from there. What changes is how much of the imitation
        term reaches the total.
        """
        for key, base in self._rwd_keys_wt_configured.items():
            self.rwd_keys_wt[key] = base * float(scales.get(key, 1.0))

    def set_target_velocity_range(self, min_velocity: float, max_velocity: float):
        """Move the band episodes draw their target velocity from, mid-run.

        Called through `VecEnv.env_method` by the training callback so a speed curriculum can
        raise the demand as the policy improves. Takes effect from the next episode; the current
        one keeps the target it started with, so a rollout is never scored against two demands.
        """
        self._min_target_velocity = float(min_velocity)
        self._max_target_velocity = float(max_velocity)

    def _change_mode_and_target_velocity_randomly(self):
        if self._target_velocity_map is not None:
            self.set_target_velocity_mode_manually(
                mode=MyoAssistLegBase.VelocityMode.MAP,
                starting_phase=0.0,
                initial_target_velocity=self._target_velocity_map.speed_at(*self._velocity_map_start_xy),
                min_target_velocity=self._min_target_velocity,
                max_target_velocity=self._max_target_velocity,
            )
            return
        modes = MyoAssistLegBase.RANDOM_VELOCITY_MODES
        velocity_mode_for_this_episode = modes[int(self.np_random.integers(len(modes)))]
        starting_phase = self.np_random.uniform(0, 2 * np.pi)
        target_velocity_period = self.np_random.uniform(
            self._min_target_velocity_period, self._max_target_velocity_period
        )  # maximum acc/dec is self._target_velocity_period / 2
        if velocity_mode_for_this_episode == MyoAssistLegBase.VelocityMode.SINUSOIDAL:
            initial_target_velocity = self._calc_sinusoidal_target_velocity(
                starting_phase, target_velocity_period, self._min_target_velocity, self._max_target_velocity, time=0.0
            )
        else:
            initial_target_velocity = self.np_random.uniform(self._min_target_velocity, self._max_target_velocity)
        # Keyword arguments, because these were positional and two of them were in the wrong
        # slots: `starting_phase` landed in `max_target_velocity`. Since a phase is drawn from
        # [0, 2*pi], the episode's speed band became [0, 6.28] m/s, and because the setter also
        # writes `_min_target_velocity` from what it is handed, the corruption carried into the
        # next reset and both bounds drifted. Measured on the shipped configs, which all declare
        # 1.25 m/s: the target actually averaged 2.94 m/s over 400 resets, with 47% of episodes
        # asking for more than 3 m/s and a maximum of 6.26. Every run in this repo before this
        # fix trained against that, so their numbers are not reproducible under it.
        self.set_target_velocity_mode_manually(
            mode=velocity_mode_for_this_episode,
            starting_phase=starting_phase,
            initial_target_velocity=initial_target_velocity,
            min_target_velocity=self._min_target_velocity,
            max_target_velocity=self._max_target_velocity,
            target_velocity_period=target_velocity_period,
        )

    def _calc_sinusoidal_target_velocity(
        self, phase: float, period: float, min_velocity: float, max_velocity: float, time: float
    ):
        return min_velocity + (max_velocity - min_velocity) * (np.sin(phase + 2 * np.pi * time / (period)) + 1) / 2

    def _modulate_target_velocity(self):
        if self._velocity_mode_for_this_episode == MyoAssistLegBase.VelocityMode.UNIFORM:
            # print(f"DEBUG:: {self.is_evaluate_mode} (mode:{self._velocity_mode_for_this_episode}, starting_phase:{self._starting_phase}, target_velocity_period:{self._target_velocity_period})")
            pass
        elif self._velocity_mode_for_this_episode == MyoAssistLegBase.VelocityMode.SINUSOIDAL:
            self._target_velocity = self._calc_sinusoidal_target_velocity(
                self._starting_phase,
                self._target_velocity_period,
                self._min_target_velocity,
                self._max_target_velocity,
                time=self.sim.data.time,
            )
        elif self._velocity_mode_for_this_episode == MyoAssistLegBase.VelocityMode.STEP:
            if self.sim.data.time - self._prev_step_changed_time > self._target_velocity_period:
                self._target_velocity = self.np_random.uniform(self._min_target_velocity, self._max_target_velocity)
                self._prev_step_changed_time = self.sim.data.time
        elif self._velocity_mode_for_this_episode == MyoAssistLegBase.VelocityMode.MAP:
            # Pelvis position from the last forward pass, i.e. at the start of this control step.
            x, y = self.sim.data.body("pelvis").xpos[:2]
            self._target_velocity = self._target_velocity_map.speed_at(x, y)

    def reset(self, **kwargs):
        self._start_target_velocity_schedule()
        return self._reset_simulation(**kwargs)

    def _start_target_velocity_schedule(self):
        """Put the target velocity at the start of the next episode's schedule.

        Runs before the simulation reset, when `sim.data.time` still holds the previous episode's
        clock, so the schedule is read at t = 0, the time the reset restarts the clock at.
        Reading it at the old clock made a sinusoidal episode start at one speed and command
        another on its first step, and put the first change of a step episode one previous
        episode's length late. Training draws a new schedule; evaluation restarts the one it
        was given.
        """
        if not self.is_evaluate_mode:
            self._change_mode_and_target_velocity_randomly()
        self._prev_step_changed_time = 0.0
        if self._velocity_mode_for_this_episode == MyoAssistLegBase.VelocityMode.SINUSOIDAL:
            self._target_velocity = self._calc_sinusoidal_target_velocity(
                self._starting_phase,
                self._target_velocity_period,
                self._min_target_velocity,
                self._max_target_velocity,
                time=0.0,
            )
        elif self._velocity_mode_for_this_episode == MyoAssistLegBase.VelocityMode.MAP:
            self._target_velocity = self._target_velocity_map.speed_at(*self._velocity_map_start_xy)
        else:
            self._target_velocity = self._initial_target_velocity

    def _reset_simulation(self, **kwargs):
        self._step_count_per_episode = 0
        self.sim.data.joint("pelvis_tx").qvel[0] = self._target_velocity

        self.sim.forward()
        # sync targets to sim_obsd
        self.robot.sync_sims(self.sim, self.sim_obsd)

        self._reset_heel_strike_buffer()
        self._reset_reward_per_step()
        self._reset_properties_per_step()

        # generate resets
        # obs = super().reset(reset_qpos= self.sim.data.qpos, reset_qvel=self.sim.data.qvel, **kwargs)
        obs = super().reset(**kwargs)
        assert self.sim.data.time == 0.0, f"reset left the clock at {self.sim.data.time}, not at the schedule's t = 0"
        return obs

    def _keyframe_pelvis_xy(self) -> tuple[float, float]:
        """World (x, y) of the pelvis in the first keyframe, where every episode starts."""
        import mujoco

        model = self.sim.model.ptr
        assert model.nkey > 0, "the velocity map is read at the start pose, which comes from keyframe 0"
        data = mujoco.MjData(model)
        data.qpos[:] = model.key_qpos[0]
        mujoco.mj_kinematics(model, data)
        x, y = data.body("pelvis").xpos[:2]
        return float(x), float(y)

    def _get_done(self):
        pelvis_height = self.sim.data.joint("pelvis_ty").qpos[0].copy()
        if pelvis_height < self._safe_height:
            return True
        return False

    def _get_device_effort(self):
        """Mean squared device-actuator ctrl, each scaled by its own ctrlrange, in [0, 1].

        Squared to match the muscle activation term, so the two reward weights are comparable.
        Zero for a model with no device actuators, so the term is inert for muscle-only runs
        whatever weight a config happens to carry.
        """
        if not len(self._device_actuator_ids):
            return 0.0
        ctrl = self.sim.data.ctrl[self._device_actuator_ids]
        return float(np.mean(np.square(ctrl / self._device_ctrl_scale)))

    def _get_muscle_activation(self):
        # Muscle entries only. `data.act` also holds the activation state of any device actuator
        # that declares its own dynamics -- UTAnkleExo_L2 makes na 24 on a 22-muscle model -- and
        # including those would charge device effort to the muscle penalty as well as to the
        # device one.
        if not self._enable_lumbar_joint:
            return self.sim.data.act[self._muscle_act_indices].copy()
        muscle_activations_with_lumbar = np.concatenate(
            (
                self.sim.data.act[self._muscle_act_indices].copy(),
                np.array([self.sim.data.actuator("lumbar_extension_motor").ctrl[0].copy()]).reshape(
                    1,
                ),
            )
        )
        return muscle_activations_with_lumbar

    def _get_max_joint_constraint_force(self):
        max_constraint_force = 0
        for sensor_name in self.joint_limit_sensor_keys:
            sensor_data = self.sim.data.sensor(sensor_name).data[0].copy()
            max_constraint_force = max(max_constraint_force, np.max(np.abs(sensor_data)))
        return max_constraint_force

    # ============ Custon Function ==============
    def _reset_properties_per_step(self):
        self._prev_pelvis_tx_pos = self.sim.data.body("pelvis").xpos[0]
        self._prev_step_time = self.sim.data.time
        self._activation_square_sum = 0
        self._footstep_delta_time = 0
        self._delta_velocity_sum = 0

    def _reset_reward_per_step(self):
        # prev reward save for non-sparse reward ( helpful for training? )
        self.reward_muscle_activation_penalty_per_step = 0
        self.reward_average_velocity_per_step = 0
        self.reward_footstep_delta_time = 0

    def _reset_heel_strike_buffer(self):
        self._r_heel_striking_value_buffer = []
        self._l_heel_striking_value_buffer = []
        self._last_heel_strike_foot = ""

    def _detect_heel_strike(self):
        r_foot_force = self._get_foot_force("r")
        l_foot_force = self._get_foot_force("l")

        self._r_heel_striking_value_buffer.append(r_foot_force)
        self._l_heel_striking_value_buffer.append(l_foot_force)

        if len(self._r_heel_striking_value_buffer) > 2:
            last_three_min = min(self._r_heel_striking_value_buffer[-3:])
            if last_three_min > 0.1 and self._last_heel_strike_foot != "right":
                self._last_heel_strike_foot = "right"
                # print("DEBUG:: right heel strike")
                return True
        if len(self._l_heel_striking_value_buffer) > 2:
            last_three_min = min(self._l_heel_striking_value_buffer[-3:])
            if last_three_min > 0.1 and self._last_heel_strike_foot != "left":
                self._last_heel_strike_foot = "left"
                # print("DEBUG:: left heel strike")
                return True
        return False

    def _get_foot_force(self, foot_side_alphabet: str):
        foot_force = (
            self.sim.data.sensor(f"{foot_side_alphabet}_foot").data.copy()[0]
            + self.sim.data.sensor(f"{foot_side_alphabet}_toes").data.copy()[0]
        )
        return foot_force

    # To override
    def _initialize_pose(self):
        self.sim.data.qpos[:] = self.sim.model.key_qpos[0][:]
        self.just_forward()
