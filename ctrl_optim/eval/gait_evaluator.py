"""Lean Control Optimization evaluator.

Mirrors the RL eval contract: rolls out an optimized reflex controller and emits
data in the RL `GaitData` JSON schema, plus an optional replay video and a
single mid-rollout skeleton frame. Camera handling is delegated to
`CameraController` (ported from the ME5374 project) for smooth follow-cam
behavior consistent with the rest of the project.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ctrl_optim.ctrl.param_layout import params_gain_set
from ctrl_optim.ctrl.reflex.reflex_interface import myoLeg_reflex
from ctrl_optim.eval.camera_setup import CameraConfig, CameraController
from rl_train.analyzer.gait_data import GaitData
from myoassist_utils.video import VideoWriter, frame_stride, realtime_fps


@dataclass
class CtrlOptimEvalConfig:
    """Inputs for a single CO evaluation run."""

    param_file: str
    sim_time: float = 10.0
    target_velocity: float = 1.25
    # myoLeg_reflex kwargs
    mode: str = "2D"
    init_pose: str = "walk_left"
    slope_deg: float = 0.0
    delayed: bool = False
    exo_bool: bool = True
    fixed_exo: bool = False
    use_4param_spline: bool = True
    max_torque: float = 10.0  # the training default (arg_parser --max_torque)
    n_points: int = 4
    # Controller layout of the run (from its training config): reflex parameter
    # blocks, prosthetic-ankle stiffness, ankle range-of-motion limits, and the
    # powered-prosthesis impedance controller.
    reflex_mode: Optional[str] = None
    optimize_stiffness: bool = False
    ankle_range: Optional[list] = None
    ankle_range_side: str = "r"
    optimize_impedance: bool = False
    # Composed env: raw assist_sim registry keys (see `python -m assist_sim list`).
    msk_key: str = "myolegs22"
    device_key: str = "Tutorial_L1"
    # Terrain: a myoassist_terrains JSON path, an inline config dict, or None (flat).
    terrain: str | dict | None = None
    # Camera + render
    camera_speed: Optional[float] = None  # defaults to target_velocity
    camera_distance: float = 3.5
    camera_elevation: float = -10.0
    camera_height: Optional[float] = None  # None -> CameraController default (0.8)
    camera_azimuth: Optional[float] = None  # None -> 90 (side view)
    render_width: int = 1920
    render_height: int = 960
    show_actuators: bool = True
    # Video (streamed to the file while the rollout runs)
    export_video: bool = False
    # Frame rate of the video, always played in real time: None renders every control step
    # (1 / env.dt); a lower rate renders every k-th step, which shortens the export.
    video_fps: Optional[float] = None


class CtrlOptimGaitEvaluator:
    """Run a reflex controller rollout and produce GaitData + skeleton frame."""

    def __init__(self, config: CtrlOptimEvalConfig):
        self.config = config

    def run(self, video_path: Optional[str] = None) -> tuple[GaitData, Optional[np.ndarray]]:
        cfg = self.config
        params = np.loadtxt(cfg.param_file)
        # Replay in the reflex gain set the parameters were optimized with (run_info.json).
        gain_set = params_gain_set(os.path.dirname(os.path.abspath(cfg.param_file)))

        env = myoLeg_reflex(
            sim_time=cfg.sim_time,
            mode=cfg.mode,
            init_pose=cfg.init_pose,
            control_params=params,
            slope_deg=cfg.slope_deg,
            delayed=cfg.delayed,
            exo_bool=cfg.exo_bool,
            fixed_exo=cfg.fixed_exo,
            use_4param_spline=cfg.use_4param_spline,
            max_torque=cfg.max_torque,
            n_points=cfg.n_points,
            msk_key=cfg.msk_key,
            device_key=cfg.device_key,
            terrain=cfg.terrain,
            reflex_mode=cfg.reflex_mode,
            optimize_stiffness=cfg.optimize_stiffness,
            ankle_range=cfg.ankle_range,
            ankle_range_side=cfg.ankle_range_side,
            optimize_impedance=cfg.optimize_impedance,
            reflex_gain_set=gain_set,
        )
        env.reset()

        mj_model = env.env.unwrapped.sim.model
        mj_data = env.env.unwrapped.sim.data

        # Smooth follow camera (DEFAULT mode tracks pelvis Y, moves X at constant speed).
        camera_ctrl = CameraController(
            env,
            config=CameraConfig.DEFAULT,
            camera_speed=cfg.camera_speed if cfg.camera_speed is not None else cfg.target_velocity,
            distance=cfg.camera_distance,
            elevation=cfg.camera_elevation,
            height=cfg.camera_height,
            azimuth=cfg.camera_azimuth,
            renderer_width=cfg.render_width,
            renderer_height=cfg.render_height,
            show_actuators=cfg.show_actuators,
        )

        gait_data = GaitData()
        timesteps = int(cfg.sim_time / env.dt)
        writer, stride = None, 1
        if cfg.export_video and video_path is not None:
            stride, fps = frame_stride(realtime_fps(env.dt), cfg.video_fps)
            try:
                writer = VideoWriter(video_path, fps)
            except Exception as e:
                print(f"Warning: video export failed: {e}")

        print(f"  Running {timesteps} timesteps...")

        try:
            skeleton_frame = self._roll_out(env, cfg, camera_ctrl, gait_data, mj_model, mj_data, timesteps, writer, stride)
        finally:
            if writer is not None:
                writer.close()
                print(f"  Replay saved to {video_path} ({writer.frames} frames at {writer.fps:g} fps)")

        try:
            env.close() if hasattr(env, "close") else None
        except Exception:
            pass

        return gait_data, skeleton_frame

    @staticmethod
    def _roll_out(env, cfg, camera_ctrl, gait_data, mj_model, mj_data, timesteps, writer, stride=1) -> Optional[np.ndarray]:
        """Step the rollout, record GaitData, stream every `stride`-th frame to `writer`, and return the
        mid-rollout frame."""
        capture_at = timesteps // 2
        skeleton_frame: Optional[np.ndarray] = None
        for i in range(timesteps):
            _, _, is_done = env.run_reflex_step_Cost()

            # Skip the first step (env settles after the first reflex step).
            if i > 0:
                gait_data.add_data(
                    mj_model=mj_model,
                    mj_data=mj_data,
                    target_velocity=cfg.target_velocity,
                )

            # Update camera every step so motion stays smooth even when we skip
            # rendering — keeps `distance_traveled` continuous.
            camera_ctrl.update_camera(i, env.dt)

            to_video = writer is not None and i % stride == 0
            if i == capture_at or to_video:
                frame = camera_ctrl.render_frame()
                if frame is not None:
                    if i == capture_at:
                        skeleton_frame = frame
                    if to_video:
                        writer.append(frame)

            if is_done:
                print(f"  Simulation terminated early at timestep {i}")
                if skeleton_frame is None:
                    skeleton_frame = camera_ctrl.render_frame()
                break
        return skeleton_frame
