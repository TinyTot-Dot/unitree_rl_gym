import argparse
import csv
from datetime import datetime
import os
import sys

import numpy as np

if not hasattr(np, "float"):
    np.float = float

import isaacgym
import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *
from legged_gym.utils import get_args, set_seed, task_registry


def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--checkpoints",
        default="50,250,500,1000,2500,5000,10000,15000,20000,25000",
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--command-x", type=float, default=0.5)
    parser.add_argument("--csv", dest="csv_path", default=None)
    eval_args, remaining_args = parser.parse_known_args()
    try:
        eval_args.checkpoints = [
            int(value.strip()) for value in eval_args.checkpoints.split(",")
        ]
    except ValueError:
        parser.error("--checkpoints must be comma-separated integers")
    if not eval_args.checkpoints or any(value < 0 for value in eval_args.checkpoints):
        parser.error("--checkpoints must contain non-negative checkpoint numbers")
    if eval_args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if not np.isfinite(eval_args.command_x):
        parser.error("--command-x must be finite")

    sys.argv = [sys.argv[0]] + remaining_args
    return get_args(), eval_args


def evaluate_checkpoint(env, runner, checkpoint_path, checkpoint_number, eval_args, seed):
    runner.load(checkpoint_path, load_optimizer=False)
    policy = runner.get_inference_policy(device=env.device)
    set_seed(seed)
    observations, _ = env.reset()

    episode_count = 0
    episode_steps = 0
    episode_timeouts = 0
    episode_durations = []
    episode_tracking_abs_errors = []
    episode_tracking_squared_errors = []
    episode_mean_forward_speeds = []
    episode_max_abs_roll = []
    episode_max_abs_pitch = []
    episode_joint_limit_violation_fractions = []

    tracking_abs_error_sum = 0.0
    tracking_squared_error_sum = 0.0
    forward_speed_sum = 0.0
    max_abs_roll = 0.0
    max_abs_pitch = 0.0
    joint_limit_violation_steps = 0
    measured_steps = 0

    max_steps = eval_args.episodes * (int(env.max_episode_length) + 2)
    with torch.inference_mode():
        for _ in range(max_steps):
            active = episode_count < eval_args.episodes
            if not active:
                break

            forward_speed = float(env.base_lin_vel[0, 0].item())
            tracking_error = forward_speed - eval_args.command_x
            roll = float(env.rpy[0, 0].item())
            pitch = float(env.rpy[0, 1].item())
            dof_positions = env.dof_pos[0]
            limit_violation = torch.any(
                (dof_positions < env.dof_pos_limits[:, 0])
                | (dof_positions > env.dof_pos_limits[:, 1])
            ).item()

            episode_steps += 1
            tracking_abs_error_sum += abs(tracking_error)
            tracking_squared_error_sum += tracking_error * tracking_error
            forward_speed_sum += forward_speed
            max_abs_roll = max(max_abs_roll, abs(roll))
            max_abs_pitch = max(max_abs_pitch, abs(pitch))
            joint_limit_violation_steps += int(limit_violation)
            measured_steps += 1

            actions = policy(observations)
            observations, _, _, dones, infos = env.step(actions.detach())
            if not bool(dones[0].item()):
                continue

            timeout_tensor = infos.get("time_outs")
            timed_out = (
                bool(timeout_tensor[0].item())
                if timeout_tensor is not None
                else False
            )
            episode_timeouts += int(timed_out)
            episode_durations.append(episode_steps * env.dt)
            episode_tracking_abs_errors.append(
                tracking_abs_error_sum / episode_steps
            )
            episode_tracking_squared_errors.append(
                tracking_squared_error_sum / episode_steps
            )
            episode_mean_forward_speeds.append(forward_speed_sum / episode_steps)
            episode_max_abs_roll.append(max_abs_roll)
            episode_max_abs_pitch.append(max_abs_pitch)
            episode_joint_limit_violation_fractions.append(
                joint_limit_violation_steps / float(episode_steps)
            )

            episode_count += 1
            episode_steps = 0
            tracking_abs_error_sum = 0.0
            tracking_squared_error_sum = 0.0
            forward_speed_sum = 0.0
            max_abs_roll = 0.0
            max_abs_pitch = 0.0
            joint_limit_violation_steps = 0

    if episode_count != eval_args.episodes:
        raise RuntimeError(
            "Checkpoint {} completed only {} of {} requested episodes".format(
                checkpoint_number, episode_count, eval_args.episodes
            )
        )

    mean_squared_error = float(np.mean(episode_tracking_squared_errors))
    return {
        "checkpoint": checkpoint_number,
        "checkpoint_path": os.path.relpath(checkpoint_path, LEGGED_GYM_ROOT_DIR),
        "seed": seed,
        "command_x_mps": eval_args.command_x,
        "episodes": episode_count,
        "timeouts": episode_timeouts,
        "falls": episode_count - episode_timeouts,
        "timeout_rate": episode_timeouts / float(episode_count),
        "mean_duration_s": float(np.mean(episode_durations)),
        "mean_forward_speed_mps": float(np.mean(episode_mean_forward_speeds)),
        "mean_abs_velocity_error_mps": float(np.mean(episode_tracking_abs_errors)),
        "velocity_rmse_mps": float(np.sqrt(mean_squared_error)),
        "mean_max_abs_roll_rad": float(np.mean(episode_max_abs_roll)),
        "mean_max_abs_pitch_rad": float(np.mean(episode_max_abs_pitch)),
        "joint_limit_violation_step_fraction": (
            float(sum(episode_joint_limit_violation_fractions) / episode_count)
        ),
        "measured_steps": measured_steps,
    }


def main():
    args, eval_args = parse_args()
    if args.task != "g1_nominal29":
        raise ValueError("This evaluator requires --task=g1_nominal29")
    if not args.load_run:
        raise ValueError("Provide --load_run with the nominal29 training run name")

    env_cfg, train_cfg = task_registry.get_cfgs(name="g1_nominal29")
    env_cfg.env.num_envs = 1
    env_cfg.terrain.mesh_type = "plane"
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.commands.heading_command = False
    env_cfg.commands.ranges.lin_vel_x = [
        eval_args.command_x,
        eval_args.command_x,
    ]
    env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
    env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]
    env_cfg.commands.ranges.heading = [0.0, 0.0]

    env, _ = task_registry.make_env(name="g1_nominal29", args=args, env_cfg=env_cfg)
    if env.num_dofs != 29 or env.num_actions != 29:
        raise RuntimeError(
            "Expected 29 DOFs/actions, got {}/{}".format(
                env.num_dofs, env.num_actions
            )
        )

    train_cfg.runner.resume = False
    runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        name="g1_nominal29",
        args=args,
        train_cfg=train_cfg,
        log_root=None,
    )

    run_dir = os.path.join(
        LEGGED_GYM_ROOT_DIR,
        "logs",
        train_cfg.runner.experiment_name,
        args.load_run,
    )
    rows = []
    seed = args.seed if args.seed is not None else train_cfg.seed
    for checkpoint_number in eval_args.checkpoints:
        checkpoint_path = os.path.join(
            run_dir, "model_{}.pt".format(checkpoint_number)
        )
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                "Checkpoint does not exist: {}".format(checkpoint_path)
            )
        row = evaluate_checkpoint(
            env,
            runner,
            checkpoint_path,
            checkpoint_number,
            eval_args,
            seed,
        )
        rows.append(row)
        print(
            "checkpoint={checkpoint} timeouts={timeouts}/{episodes} "
            "mean_duration_s={mean_duration_s:.2f} "
            "forward_speed={mean_forward_speed_mps:.3f}m/s "
            "velocity_rmse={velocity_rmse_mps:.3f}m/s "
            "joint_limit_fraction={joint_limit_violation_step_fraction:.4f}".format(
                **row
            ),
            flush=True,
        )

    if eval_args.csv_path:
        csv_path = os.path.abspath(eval_args.csv_path)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(
            LEGGED_GYM_ROOT_DIR,
            "logs",
            train_cfg.runner.experiment_name,
            "evaluations",
            "nominal29_checkpoints_seed{}_{}.csv".format(seed, timestamp),
        )
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("Checkpoint comparison complete: {}".format(csv_path))


if __name__ == "__main__":
    main()
