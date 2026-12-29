#!/usr/bin/env python3
"""Control Optimization evaluation entry point.

Streamlined replacement for the legacy Tkinter GUI eval. Reads a JSON config that
points to a results directory + parameter file + pickle, runs the rollout via
`CtrlOptimGaitEvaluator`, and renders a single unified composite figure.

Usage:
    python -m ctrl_optim.run_eval --config path/to/eval_config.json
    python -m ctrl_optim.run_eval --results-dir <dir> [overrides...]

Values are resolved in this order: an explicit CLI flag, the JSON config, the
training config (.bat or .sh) that `train.py` copies into the results directory,
and the defaults of `CtrlOptimEvalConfig`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

from ctrl_optim.eval.gait_evaluator import (
    CtrlOptimEvalConfig,
    CtrlOptimGaitEvaluator,
)
from ctrl_optim.optim.optim_utils.config_parser import parse_bat_config
from myoassist_utils.eval_utils import (
    CompositeInputs,
    build_composite,
    write_muscle_emg_metrics,
    load_cma_fitness,
)
from myoassist_utils.env_spec import slope_deg_from_terrain

# The kinematic reference of the CO tracking cost (one gait cycle, 100 samples), in the
# reflex controller's angle convention. Columns: trunk pitch, then hip, knee, and ankle of
# the left leg from left heel strike, then of the right leg.
REFERENCE_CSV = Path(__file__).resolve().parent / "optim" / "ref_data" / "ref_kinematics_radians.csv"


def _load_reference(msk_key: str):
    """CO kinematic reference as right-leg joint angles (rad) over one gait cycle.

    The left-leg columns start at a heel strike of that leg, so they are the
    ipsilateral cycle for the report's right-heel-strike strides. The angles are
    converted from the reflex convention (phi_hip = pi - hip_flexion, phi_knee =
    pi + knee_sign * knee_angle, phi_ankle = pi/2 - ankle_angle) to joint angles.
    """
    try:
        ref = np.genfromtxt(REFERENCE_CSV, delimiter=",")
    except Exception as e:
        print(f"Warning: could not load reference data ({REFERENCE_CSV}): {e}")
        return None
    knee_sign = -1.0 if msk_key in ("myolegs", "myofullbody") else 1.0  # 80-muscle knee flexes positive
    return {
        "q_hip_flexion_r": np.pi - ref[:, 1],
        "q_knee_angle_r": knee_sign * (ref[:, 2] - np.pi),
        "q_ankle_angle_r": 0.5 * np.pi - ref[:, 3],
    }


def _training_config(results_dir: str) -> dict:
    """Settings of the training run, from the .bat/.sh that train.py copies into results_dir."""
    path = _find_in_dir(results_dir, ".bat") or _find_in_dir(results_dir, ".sh")
    if not path:
        return {}
    cfg = parse_bat_config(path)
    print(f"Training config: {os.path.basename(path)}")
    return {k: v for k, v in cfg.items() if v is not None}


def _find_in_dir(results_dir: str, suffix: str) -> Optional[str]:
    matches = sorted(glob.glob(os.path.join(results_dir, f"*{suffix}")))
    return matches[0] if matches else None


def _resolve_paths(
    results_dir: str, param_file: Optional[str], pkl_file: Optional[str], param_type: str
) -> tuple[str, Optional[str]]:
    """Auto-locate param/pkl files in results_dir if not explicitly given."""
    if not param_file:
        suffix = "_Best.txt" if param_type == "Best" else "_BestLast.txt"
        param_file = _find_in_dir(results_dir, suffix)
        if not param_file:
            raise FileNotFoundError(f"No *{suffix} found in {results_dir}")
    if not pkl_file:
        pkl_file = _find_in_dir(results_dir, "_Pickle.pkl")
    return param_file, pkl_file


def _build_config_from_args(args, cfg_dict: dict) -> tuple[CtrlOptimEvalConfig, str, Optional[str], str]:
    results_dir = args.results_dir or cfg_dict.get("results_dir")
    if not results_dir:
        raise ValueError("results_dir must be set via --results-dir or in the JSON config.")

    param_file, pkl_file = _resolve_paths(
        results_dir,
        args.param_file or cfg_dict.get("param_file"),
        args.pkl_file or cfg_dict.get("pkl_file"),
        args.param_type or cfg_dict.get("param_type", "Best"),
    )

    output_dir = args.output_dir or cfg_dict.get("output_dir") or os.path.join(results_dir, "eval_output")
    os.makedirs(output_dir, exist_ok=True)

    # Build evaluator config. CLI overrides JSON; JSON overrides the training config;
    # the training config overrides the evaluator defaults.
    train_cfg = _training_config(results_dir)
    defaults = CtrlOptimEvalConfig(param_file=param_file)

    def pick(name):
        cli_val = getattr(args, name, None)
        if cli_val is not None:
            return cli_val
        if name in cfg_dict:
            return cfg_dict[name]
        if name in train_cfg:
            return train_cfg[name]
        return getattr(defaults, name)

    terrain = pick("terrain")
    eval_config = CtrlOptimEvalConfig(
        param_file=param_file,
        sim_time=pick("sim_time"),
        target_velocity=pick("target_velocity"),
        mode=pick("mode"),
        init_pose=pick("init_pose"),
        slope_deg=slope_deg_from_terrain(terrain),
        delayed=pick("delayed"),
        exo_bool=pick("exo_bool"),
        fixed_exo=pick("fixed_exo"),
        use_4param_spline=pick("use_4param_spline"),
        max_torque=pick("max_torque"),
        n_points=pick("n_points"),
        msk_key=pick("msk_key"),
        device_key=pick("device_key"),
        reflex_mode=pick("reflex_mode"),
        optimize_stiffness=pick("optimize_stiffness"),
        ankle_range=pick("ankle_range"),
        ankle_range_side=pick("ankle_range_side"),
        optimize_impedance=pick("optimize_impedance"),
        terrain=terrain,
        camera_speed=cfg_dict.get("camera_speed"),
        camera_distance=cfg_dict.get("camera_distance", 3.5),
        camera_elevation=cfg_dict.get("camera_elevation", -10.0),
        camera_height=cfg_dict.get("camera_height"),
        camera_azimuth=cfg_dict.get("camera_azimuth"),
        render_width=cfg_dict.get("render_width", 1920),
        render_height=cfg_dict.get("render_height", 960),
        show_actuators=cfg_dict.get("show_actuators", True),
        video_fps=args.video_fps if args.video_fps is not None else cfg_dict.get("video_fps"),
    )
    return eval_config, output_dir, pkl_file, results_dir


def main():
    parser = argparse.ArgumentParser(description="Control Optimization evaluation.")
    parser.add_argument("--config", type=str, help="Path to JSON eval config.")
    parser.add_argument("--results-dir", type=str)
    parser.add_argument("--param-file", type=str)
    parser.add_argument("--pkl-file", type=str)
    parser.add_argument("--output-dir", type=str)
    parser.add_argument("--param-type", choices=["Best", "BestLast"], default=None)
    parser.add_argument("--sim-time", type=float, default=None)
    parser.add_argument("--target-velocity", type=float, default=None)
    parser.add_argument("--mode", choices=["2D", "3D"], default=None)
    parser.add_argument("--init-pose", default=None)
    parser.add_argument("--exo-bool", type=lambda v: v.lower() == "true", default=None)
    parser.add_argument("--no-show", action="store_true", help="Skip pop-out window.")
    parser.add_argument(
        "--export-video",
        action="store_true",
        help="Record the full rollout and write replay.mp4 (real time) to the output dir.",
    )
    parser.add_argument(
        "--video-fps",
        type=float,
        default=None,
        help="Frame rate of the replay (default: every control step, 50 fps). A lower rate renders fewer frames.",
    )
    parser.add_argument(
        "--no-emg-overlay", action="store_true", help="Leave the reference EMG off the muscle activation panels."
    )
    args = parser.parse_args()

    cfg_dict: dict = {}
    if args.config:
        with open(args.config, "r") as f:
            cfg_dict = json.load(f)

    eval_config, output_dir, pkl_file, results_dir = _build_config_from_args(args, cfg_dict)

    print("=" * 60)
    print("Control Optimization Evaluation")
    print("=" * 60)
    print(f"Results dir: {results_dir}")
    print(f"Param file:  {os.path.basename(eval_config.param_file)}")
    print(f"Pickle file: {os.path.basename(pkl_file) if pkl_file else '(none)'}")
    print(f"Output dir:  {output_dir}")
    print("=" * 60)

    # 1. Rollout (optionally record full video)
    if args.export_video or cfg_dict.get("export_video"):
        eval_config.export_video = True
    video_path = os.path.join(output_dir, "replay.mp4") if eval_config.export_video else None
    evaluator = CtrlOptimGaitEvaluator(eval_config)
    gait_data, skeleton_frame = evaluator.run(video_path=video_path)

    # Persist gait data in RL schema so downstream analyzers can reuse it
    gait_json_path = os.path.join(output_dir, "gait_evaluated_data.json")
    gait_data.save_json_data(gait_json_path)
    print(f"  Gait data saved to {gait_json_path}")

    # 2. CMA fitness — prefer outcmaes/*_fit.dat, fall back to pkl es.fit.hist
    cma_fitness = None
    try:
        fb, fm, fw = load_cma_fitness(results_dir, pkl_file)
        if fb is not None:
            cma_fitness = (fb, fm, fw)
            extras = "best+median+worst" if fm is not None else "best only"
            print(f"  Loaded CMA fitness history ({len(fb)} generations, {extras})")
    except Exception as e:
        print(f"Warning: could not load CMA fitness: {e}")

    metadata = {
        "Param file": os.path.basename(eval_config.param_file),
        "Model": f"{eval_config.msk_key} + {eval_config.device_key}",
        "Mode": eval_config.mode,
        "Init pose": eval_config.init_pose,
        "Sim time": f"{eval_config.sim_time:.1f} s",
        "Target velocity": f"{eval_config.target_velocity:.2f} m/s",
        "Slope": f"{eval_config.slope_deg:.1f} deg",
        "Exo": (f"on, max torque {eval_config.max_torque:g} Nm" if eval_config.exo_bool else "off"),
    }
    if cma_fitness is not None:
        metadata["CMA generations"] = str(len(cma_fitness[0]))

    # 3. Composite figure (with the kinematic reference of the CO tracking cost)
    composite_path = os.path.join(output_dir, "composite.png")
    build_composite(
        CompositeInputs(
            gait_data=gait_data,
            skeleton_frame=skeleton_frame,
            ref_data=_load_reference(eval_config.msk_key),
            cma_fitness=cma_fitness,
            title=os.path.basename(results_dir),
            metadata=metadata,
        ),
        save_path=composite_path,
        show=not args.no_show,
        emg_overlay=not (args.no_emg_overlay or cfg_dict.get("no_emg_overlay", False)),
    )

    # 4. Activation vs the reference EMG, per right-side muscle (correlation, time above 0.9)
    metrics_path = write_muscle_emg_metrics(gait_data, os.path.join(output_dir, "muscle_emg_metrics.csv"))
    print(f"  Muscle activation vs reference EMG saved to {metrics_path}")


if __name__ == "__main__":
    main()
