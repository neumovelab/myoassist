"""Evaluate the same configuration trained with several seeds.

Every session is evaluated in the same episodes: the varying-speed rollout of `run_policy_eval.py
--varying` (target speed 0.8-1.4 m/s, 1200 control steps), once per evaluation seed. An evaluation
seed sets the start frame of the episode, and the policy is deterministic.

Usage:
    python -m rl_train.run_seed_eval <session_dir> <session_dir> ... --output-dir <dir>

Outputs, in the output directory:
    seeds.csv               one row per session, then the mean and the s.d. (n - 1) over the sessions
    episodes.csv            the same quantities, one row per evaluation episode
    gait_cycle.csv          activation of the right-leg muscles and output of the right device over the gait
                            cycle (mean and s.d. over the strides of a session), with the reference EMG
    training_curves.pdf     return against environment steps, one line per training seed (also .png, .csv)

Each row of `seeds.csv` is the mean over the session's episodes. The quantities of one episode:
    completed               1 if the model walked for the whole episode without falling
    total_reward            sum of the reward of the session's own configuration
    speed_rmse_m_s          RMS difference between the pelvis forward velocity (2 Hz low-pass) and the target
    <joint>_rmse_deg        RMS difference of the right joint angle from the reference curve of the report,
                            over every stride and 101 points of the gait cycle
    mean_activation         mean over the episode and all muscles of both legs
    peak_<device>_<unit>    peak output of the right device in each stride, averaged over the strides
    activation_<muscle>     mean over the gait cycle (right leg)
    emg_r_<muscle>          correlation of the stride-averaged activation with the reference EMG (right leg)
An episode that ended in a fall counts up to the fall. The quantities over strides are empty if it
holds no full stride, and `episodes_with_strides` says how many episodes they average.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
import multiprocessing
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from myoassist_utils.eval_utils import (
    JOINT_KEYS,
    REF_KEYS,
    _device_output,
    _lowpass,
    _segment_and_average,
    _segments_r,
    right_actuators,
)
from myoassist_utils.reference_emg import MUSCLE_GROUPS, muscle_group, reference_curve
from rl_train.analyzer.gait_data import GaitData

EVALUATION_SEEDS = tuple(range(101, 111))
# One colour per training seed, in the order the sessions are given.
SEED_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")


def episode_metrics(gait_data: GaitData, reference: dict, fs: float) -> tuple[dict, dict]:
    """The quantities of one episode, and its strides per channel, [strides, 101 points]."""
    series, info = gait_data.series_data, gait_data.metadata["actuator_info"]
    velocity = np.array([v[0] for v in series["joint_data"]["pelvis_tx"]["qvel"]])
    target = np.array([v[0] for v in series["target_data"]["target_velocity"]])
    muscles = [name for name in info if info[name]["muscle"]]
    metrics = {
        "steps": gait_data.metadata["data_length"],
        "completed": int(not gait_data.metadata["fell"]),
        "total_reward": gait_data.metadata["total_reward"],
        "speed_rmse_m_s": np.sqrt(np.mean((_lowpass(velocity, fs=fs) - target) ** 2)),
        "mean_activation": np.mean([series["actuator_data"][name]["act"] for name in muscles]),
    }

    segments = _segments_r(gait_data)
    metrics["strides"] = len(segments)
    if not segments:
        return metrics, {}

    for joint, _limit, label in JOINT_KEYS:
        x, _, _, angles = _segment_and_average(series["joint_data"][joint]["qpos"], segments)
        curve = reference[REF_KEYS[joint]]
        curve = np.interp(x, np.linspace(0, 100, len(curve)), curve)
        metrics[f"{label}_rmse_deg"] = np.rad2deg(np.sqrt(np.mean((angles - curve) ** 2)))

    strides = {}
    muscles_r, devices_r = right_actuators(gait_data)
    for name in muscles_r:
        muscle = name[:-2]
        _, mean, _, strides[muscle] = _segment_and_average(series["actuator_data"][name]["act"], segments)
        metrics[f"activation_{muscle}"] = mean.mean()
        if muscle_group(muscle) is not None:
            metrics[f"emg_r_{muscle}"] = np.corrcoef(mean, reference_curve(muscle_group(muscle), n_points=101))[0, 1]
    for name in devices_r:
        sign, unit = _device_output(gait_data, name)
        channel = f"{name}_{unit.replace('·', '')}"  # plain ASCII column names
        _, _, _, output = _segment_and_average(series["actuator_data"][name]["force"], segments)
        strides[channel] = sign * output
        metrics[f"peak_{channel}"] = strides[channel].max(axis=1).mean()
    return metrics, strides


def evaluate_session(session: pathlib.Path, eval_seeds, steps: int | None) -> tuple[pd.DataFrame, dict]:
    """Every evaluation episode of a session's last checkpoint, and its strides pooled per channel."""
    import torch

    from rl_train.analyzer.gait_evaluate import VARYING_SPEED_ROLLOUT, ImitationGaitEvaluator
    from rl_train.envs.myoassist_leg_base import MyoAssistLegBase
    from rl_train.train.train_configs.config_imitation import ImitationTrainSessionConfig
    from rl_train.utils.data_types import DictionableDataclass
    from rl_train.utils.train_checkpoint_data_imitation import ImitationTrainCheckpointData
    from rl_train.utils.train_log_handler import TrainLogHandler

    torch.set_num_threads(1)  # the sessions run in parallel, one process each
    config = DictionableDataclass.create(ImitationTrainSessionConfig, json.loads((session / "session_config.json").read_text()))
    training_seed = config.env_params.seed
    log_handler = TrainLogHandler(str(session))
    log_handler.load_log_data(ImitationTrainCheckpointData)
    with contextlib.redirect_stdout(io.StringIO()):
        evaluator = ImitationGaitEvaluator(log_handler, config)
        evaluator.load_reference_data()
        evaluator.initialize_env()
        model = evaluator.load_model()

    conditions = dict(VARYING_SPEED_ROLLOUT)
    num_timesteps = conditions.pop("num_timesteps") if steps is None else steps
    conditions.pop("num_timesteps", None)
    conditions["velocity_mode"] = MyoAssistLegBase.VelocityMode[conditions["velocity_mode"]]
    with np.load("rl_train/reference_data/segmented.npz", allow_pickle=True) as data:
        reference = {key: data[key] for key in REF_KEYS.values()}

    rows, pooled = [], {}
    for seed in eval_seeds:
        gait_data = evaluator.rollout(model, max_timestep=num_timesteps, terminate_when_done=True, seed=seed, **conditions)
        metrics, strides = episode_metrics(gait_data, reference, config.env_params.control_framerate)
        rows.append(
            {
                "training_seed": training_seed,
                "session": session.name,
                "checkpoint_steps": log_handler.log_datas[-1].num_timesteps,
                "evaluation_seed": seed,
                **metrics,
            }
        )
        for channel, values in strides.items():
            pooled.setdefault(channel, []).append(values)
        print(
            f"  training seed {training_seed}, evaluation seed {seed}: {metrics['steps']} steps, "
            f"return {metrics['total_reward']:.2f}, speed RMSE {metrics['speed_rmse_m_s']:.3f} m/s",
            flush=True,
        )
    return pd.DataFrame(rows), {channel: np.vstack(values) for channel, values in pooled.items()}


def summarize(episodes: pd.DataFrame) -> pd.DataFrame:
    """One row per session (mean over its episodes), then the mean and s.d. over the sessions."""
    groups = episodes.groupby(["training_seed", "session", "checkpoint_steps"], sort=False)
    rows = groups.mean().drop(columns="evaluation_seed")
    rows.insert(0, "episodes", groups.size())
    rows.insert(1, "episodes_completed", groups["completed"].sum())
    rows.insert(2, "episodes_with_strides", groups["strides"].agg(lambda strides: int((strides > 0).sum())))
    rows = rows.drop(columns="completed").reset_index()
    values = rows.drop(columns=["training_seed", "session", "checkpoint_steps"])
    summary = pd.DataFrame([values.mean(), values.std(ddof=1)])
    summary.insert(0, "training_seed", ["mean", "sd"])
    table = pd.concat([rows, summary], ignore_index=True)
    return table.astype({"checkpoint_steps": "Int64"})


def gait_cycle_table(training_seed: int, strides: dict) -> pd.DataFrame:
    tables = []
    for channel, values in strides.items():
        group = MUSCLE_GROUPS.get(channel)  # None for a device and for a muscle without a reference
        emg = np.full(101, np.nan) if group is None else reference_curve(group, n_points=101)
        tables.append(
            pd.DataFrame(
                {
                    "training_seed": training_seed,
                    "channel": channel,
                    "gait_cycle_percent": np.arange(101),
                    "mean": values.mean(axis=0),
                    "sd": values.std(axis=0),
                    "strides": len(values),
                    "reference_emg": emg,
                }
            )
        )
    return pd.concat(tables, ignore_index=True)


def training_curve(session: pathlib.Path) -> pd.DataFrame:
    """Return against environment steps, with the sessions this one continued from in front.

    A continued session keeps counting from the checkpoint it loaded, so the curve of the session
    before it is cut at that checkpoint. That session must be in the same folder.
    """
    config = json.loads((session / "session_config.json").read_text())
    log = json.loads((session / "train_log.json").read_text())["log_datas"]
    curve = pd.DataFrame(
        {
            "training_seed": config["env_params"]["seed"],
            "session": session.name,
            "steps": [entry["num_timesteps"] for entry in log],
            "return": [entry["average_reward_per_episode"] for entry in log],
        }
    )
    checkpoint = config["env_params"].get("prev_trained_policy_path")
    if not checkpoint:
        return curve
    checkpoint = pathlib.PureWindowsPath(checkpoint)  # accepts both separators
    previous = training_curve(session.parent / checkpoint.parts[-3])
    return pd.concat([previous[previous["steps"] <= int(checkpoint.stem.removeprefix("model_"))], curve], ignore_index=True)


def plot_training_curves(curves: pd.DataFrame, path: pathlib.Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    seeds = curves["training_seed"].unique()
    assert len(seeds) <= len(SEED_COLORS), f"{len(seeds)} training seeds, but only {len(SEED_COLORS)} line colours"
    for seed, color in zip(seeds, SEED_COLORS):
        for i, (_, stage) in enumerate(curves[curves["training_seed"] == seed].groupby("session", sort=False)):
            label = f"seed {seed}" if i == 0 else None
            ax.plot(stage["steps"] / 1e6, stage["return"], color=color, linewidth=1.2, label=label)
            if i > 0 and seed == seeds[0]:
                ax.axvline(stage["steps"].iloc[0] / 1e6, color="#666666", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Environment steps (million)")
    ax.set_ylabel("Mean return of the training episodes")
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0)
    ax.legend(frameon=False, ncols=len(seeds), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)


def median_seed(summary: pd.DataFrame) -> int:
    """The training seed whose mean evaluation return is the median (the lower of two for an even count)."""
    seeds = summary[~summary["training_seed"].isin(["mean", "sd"])].sort_values("total_reward")
    return int(seeds["training_seed"].iloc[(len(seeds) - 1) // 2])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", nargs="+", type=pathlib.Path, help="Session folders, one per training seed.")
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=list(EVALUATION_SEEDS))
    parser.add_argument("--steps", type=int, default=None, help="Control steps per episode (default 1200).")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    curves = pd.concat([training_curve(session) for session in args.sessions], ignore_index=True)
    # Spawned, because a forked process would inherit the renderer and thread state of this one.
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=len(args.sessions), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [pool.submit(evaluate_session, session, args.eval_seeds, args.steps) for session in args.sessions]
        results = [job.result() for job in jobs]
    episodes = pd.concat([table for table, _ in results], ignore_index=True)
    cycles = [gait_cycle_table(table["training_seed"].iloc[0], strides) for table, strides in results if strides]
    assert episodes.groupby("training_seed")["session"].nunique().max() == 1, "two sessions have the same training seed"
    summary = summarize(episodes)

    episodes.to_csv(args.output_dir / "episodes.csv", index=False)
    summary.to_csv(args.output_dir / "seeds.csv", index=False)
    if cycles:
        pd.concat(cycles, ignore_index=True).to_csv(args.output_dir / "gait_cycle.csv", index=False)
    curves.to_csv(args.output_dir / "training_curves.csv", index=False)
    plot_training_curves(curves, args.output_dir / "training_curves.pdf")

    print(summary.iloc[:, :12].to_string(index=False))
    print(f"Training seed with the median evaluation return: {median_seed(summary)}")


if __name__ == "__main__":
    main()
