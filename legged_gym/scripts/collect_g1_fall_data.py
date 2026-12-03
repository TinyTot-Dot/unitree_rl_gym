import argparse
import csv
from datetime import datetime
import itertools
import json
import os
import sys

import numpy as np

if not hasattr(np, "float"):
    np.float = float

import isaacgym
import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *
from legged_gym.scripts.g1_contact_metrics import ground_contact_forces
from legged_gym.scripts.g1_video import G1GifRecorder
from legged_gym.utils import get_args, set_seed, task_registry


def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-h", "--help", action="help")
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", type=int, required=True)
    parser.add_argument("--episodes-per-condition", type=int, default=5)
    parser.add_argument("--push-forces-n", default="300,600,900")
    parser.add_argument("--push-duration-seconds", type=float, default=0.15)
    parser.add_argument("--trigger-seconds", type=float, default=1.0)
    parser.add_argument("--max-duration-seconds", type=float, default=6.0)
    parser.add_argument("--command-x", type=float, default=0.5)
    parser.add_argument("--min-fall-rate", type=float, default=0.8)
    parser.add_argument("--failure-force-threshold-n", type=float, default=600.0)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--skip-ground-contact-pairs", action="store_true")
    parser.add_argument("--output-dir", default=None)
    eval_args, remaining_args = parser.parse_known_args()

    try:
        eval_args.push_forces_n = [
            float(value.strip()) for value in eval_args.push_forces_n.split(",")
        ]
    except ValueError:
        parser.error("--push-forces-n must be comma-separated numbers")
    if eval_args.checkpoint < 0:
        parser.error("--checkpoint must be a non-negative integer")
    if eval_args.episodes_per_condition < 1:
        parser.error("--episodes-per-condition must be at least 1")
    if not eval_args.push_forces_n or any(
        not np.isfinite(force) or force <= 0.0 for force in eval_args.push_forces_n
    ):
        parser.error("--push-forces-n must contain positive finite values")
    if not np.isfinite(eval_args.push_duration_seconds) or eval_args.push_duration_seconds <= 0:
        parser.error("--push-duration-seconds must be finite and positive")
    if (
        not np.isfinite(eval_args.trigger_seconds)
        or eval_args.trigger_seconds < 0.0
    ):
        parser.error("--trigger-seconds must be finite and non-negative")
    if (
        not np.isfinite(eval_args.max_duration_seconds)
        or eval_args.max_duration_seconds <= eval_args.trigger_seconds
    ):
        parser.error(
            "--max-duration-seconds must be finite and greater than trigger time"
        )
    if not np.isfinite(eval_args.command_x):
        parser.error("--command-x must be finite")
    if not np.isfinite(eval_args.min_fall_rate) or not (
        0.0 <= eval_args.min_fall_rate <= 1.0
    ):
        parser.error("--min-fall-rate must be between 0 and 1")
    if (
        not np.isfinite(eval_args.failure_force_threshold_n)
        or eval_args.failure_force_threshold_n < 0.0
    ):
        parser.error("--failure-force-threshold-n must be finite and non-negative")

    if eval_args.record_video:
        remaining_args.append("--render_offscreen")
    sys.argv = [sys.argv[0]] + remaining_args
    return get_args(), eval_args


def tensor_to_numpy(tensor):
    return tensor.detach().cpu().numpy().copy()


def capture_state(env, include_ground_contact=True):
    state = {
        "root_state": tensor_to_numpy(env.root_states[0]),
        "rpy": tensor_to_numpy(env.rpy[0]),
        "dof_position": tensor_to_numpy(env.dof_pos[0]),
        "dof_velocity": tensor_to_numpy(env.dof_vel[0]),
        "torque": tensor_to_numpy(env.torques[0]),
        "contact_force": tensor_to_numpy(env.contact_forces[0]),
        "command": tensor_to_numpy(env.commands[0]),
    }
    if include_ground_contact:
        state["ground_contact_force"] = ground_contact_forces(env)
    return state


def make_conditions(push_forces_n):
    conditions = [("no_push", 0.0, np.asarray([1.0, 0.0], dtype=np.float32))]
    directions = (
        ("forward", [1.0, 0.0]),
        ("backward", [-1.0, 0.0]),
        ("left", [0.0, 1.0]),
        ("right", [0.0, -1.0]),
    )
    for force in push_forces_n:
        for direction_name, direction_xy in directions:
            conditions.append(
                (
                    "{}_{}N".format(direction_name, int(force)),
                    force,
                    np.asarray(direction_xy, dtype=np.float32),
                )
            )
    return conditions


def collect_episode(
    env,
    policy,
    condition_name,
    push_force_n,
    push_direction_xy,
    episode_number,
    seed,
    eval_args,
    output_dir,
    body_names,
    dof_names,
    include_ground_contact,
    video_recorder=None,
):
    set_seed(seed)
    push_cfg = env.cfg.external_push
    push_cfg.force_range_n = [push_force_n, push_force_n]
    push_cfg.duration_range_s = [
        eval_args.push_duration_seconds,
        eval_args.push_duration_seconds,
    ]
    push_cfg.onset_range_s = [
        eval_args.trigger_seconds,
        eval_args.trigger_seconds,
    ]
    push_cfg.random_direction = False
    push_cfg.direction_xy = push_direction_xy.tolist()
    observations, _ = env.reset()
    video_path = None
    if video_recorder is not None:
        video_path = os.path.join(
            output_dir,
            "episode_{:04d}_{}.gif".format(episode_number, condition_name),
        )
        video_recorder.begin_episode(env.dt)

    trajectory = {
        "observations": [],
        "actions": [],
        "root_states": [],
        "rpy": [],
        "dof_positions": [],
        "dof_velocities": [],
        "torques": [],
        "contact_forces": [],
        "commands": [],
        "push_force_trace_n": [],
        "push_active": [],
        "fallen": [],
        "timeout": [],
    }
    if include_ground_contact:
        trajectory["ground_contact_forces"] = []
    terminal_state = {}
    original_check_termination = env.check_termination

    def check_termination_and_capture():
        original_check_termination()
        if video_recorder is not None:
            video_recorder.capture()
        if bool(env.reset_buf[0].item()):
            terminal_state["state"] = capture_state(env, include_ground_contact)
            terminal_state["timeout"] = bool(env.time_out_buf[0].item())

    env.check_termination = check_termination_and_capture
    max_steps = int(env.max_episode_length) + 3
    timeout = False

    try:
        with torch.no_grad():
            for step in range(max_steps):
                episode_step = int(env.episode_length_buf[0].item())
                push_now = (
                    push_force_n > 0.0
                    and episode_step >= int(env.external_push_start[0].item())
                    and episode_step
                    < int(
                        env.external_push_start[0].item()
                        + env.external_push_duration[0].item()
                    )
                )

                action_observation = observations[0].detach().cpu().numpy().copy()
                actions = policy(observations)
                action = actions[0].detach().cpu().numpy().copy()
                observations, _, _, dones, _ = env.step(actions.detach())

                done = bool(dones[0].item())
                if done:
                    if "state" not in terminal_state:
                        raise RuntimeError(
                            "Termination occurred without a captured terminal state"
                        )
                    state = terminal_state["state"]
                    timeout = terminal_state["timeout"]
                else:
                    state = capture_state(env, include_ground_contact)

                trajectory["observations"].append(action_observation)
                trajectory["actions"].append(action)
                trajectory["root_states"].append(state["root_state"])
                trajectory["rpy"].append(state["rpy"])
                trajectory["dof_positions"].append(state["dof_position"])
                trajectory["dof_velocities"].append(state["dof_velocity"])
                trajectory["torques"].append(state["torque"])
                trajectory["contact_forces"].append(state["contact_force"])
                if include_ground_contact:
                    trajectory["ground_contact_forces"].append(
                        state["ground_contact_force"]
                    )
                trajectory["commands"].append(state["command"])
                trajectory["push_force_trace_n"].append(
                    push_force_n if push_now else 0.0
                )
                trajectory["push_active"].append(push_now)
                trajectory["fallen"].append(
                    state["root_state"][2] < 0.45
                    or abs(state["rpy"][0]) > 0.8
                    or abs(state["rpy"][1]) > 1.0
                )
                trajectory["timeout"].append(timeout if done else False)

                if done:
                    break
    finally:
        env.check_termination = original_check_termination

    if video_recorder is not None:
        video_recorder.save_episode(video_path)

    if not trajectory["actions"]:
        raise RuntimeError("Episode produced no transitions")

    arrays = {
        name: np.asarray(values)
        for name, values in trajectory.items()
    }
    contact_norms = np.linalg.norm(arrays["contact_forces"], axis=2)
    ground_contact_norms = (
        np.linalg.norm(arrays["ground_contact_forces"], axis=2)
        if include_ground_contact
        else np.zeros_like(contact_norms)
    )
    peak_contact_force = np.max(contact_norms, axis=0)
    contact_impulse = np.sum(contact_norms, axis=0) * env.dt
    ground_peak_contact_force = np.max(ground_contact_norms, axis=0)
    ground_contact_impulse = np.sum(ground_contact_norms, axis=0) * env.dt
    max_abs_torque = np.max(np.abs(arrays["torques"]), axis=0)
    fallen = bool(np.any(arrays["fallen"]))
    final_state = arrays["root_states"][-1]
    final_rpy = arrays["rpy"][-1]
    recovered_at_end = (
        final_state[2] >= 0.60
        and abs(final_rpy[0]) <= 0.35
        and abs(final_rpy[1]) <= 0.35
    )
    fall_indices = np.flatnonzero(arrays["fallen"])
    impact_contact_norms = (
        contact_norms[fall_indices[0] :]
        if fallen
        else np.zeros((0, len(body_names)), dtype=np.float32)
    )
    impact_peak_force = (
        impact_contact_norms.max(axis=0)
        if fallen
        else np.zeros(len(body_names), dtype=np.float32)
    )
    impact_contact_impulse = impact_contact_norms.sum(axis=0) * env.dt
    ground_impact_contact_norms = (
        ground_contact_norms[fall_indices[0] :]
        if fallen
        else np.zeros((0, len(body_names)), dtype=np.float32)
    )
    ground_impact_peak_force = (
        ground_impact_contact_norms.max(axis=0)
        if fallen
        else np.zeros(len(body_names), dtype=np.float32)
    )
    ground_impact_contact_impulse = ground_impact_contact_norms.sum(axis=0) * env.dt
    outcome = "fall" if fallen else ("timeout" if timeout else "censored")

    episode_path = os.path.join(
        output_dir,
        "episode_{:04d}_{}.npz".format(episode_number, condition_name),
    )
    np.savez_compressed(
        episode_path,
        **arrays,
        body_names=np.asarray(body_names, dtype=str),
        dof_names=np.asarray(dof_names, dtype=str),
        push_force_magnitude_n=np.asarray(push_force_n, dtype=np.float32),
        push_direction_xy=np.asarray(push_direction_xy, dtype=np.float32),
        push_duration_seconds=np.asarray(
            eval_args.push_duration_seconds, dtype=np.float32
        ),
        perturbation_model=np.asarray("rigid_body_force_pulse"),
        contact_force_source=np.asarray("net_contact_force_tensor"),
        ground_contact_force_source=np.asarray(
            "rigid_contact_pair_normal_force_lambda_for_ground_body_index_minus_one"
            if include_ground_contact
            else "not_recorded"
        ),
        trigger_seconds=np.asarray(eval_args.trigger_seconds, dtype=np.float32),
        dt=np.asarray(env.dt, dtype=np.float32),
    )

    row = {
        "episode": episode_number,
        "condition": condition_name,
        "outcome": outcome,
        "fallen": fallen,
        "recovered_at_end": recovered_at_end,
        "final_base_height_m": float(final_state[2]),
        "final_abs_roll_rad": float(abs(final_rpy[0])),
        "final_abs_pitch_rad": float(abs(final_rpy[1])),
        "steps": len(arrays["actions"]),
        "duration_seconds": float(len(arrays["actions"]) * env.dt),
        "push_force_n": float(push_force_n),
        "push_duration_requested_s": eval_args.push_duration_seconds,
        "push_duration_applied_s": float(
            np.count_nonzero(arrays["push_active"]) * env.dt
        ),
        "push_impulse_ns": float(
            np.sum(arrays["push_force_trace_n"]) * env.dt
        ),
        "push_direction_x": float(push_direction_xy[0]),
        "push_direction_y": float(push_direction_xy[1]),
        "push_applied": bool(np.any(arrays["push_active"])),
        "video_file": os.path.basename(video_path) if video_path else "",
        "mean_forward_speed_mps": float(np.mean(arrays["root_states"][:, 7])),
        "max_abs_roll_rad": float(np.max(np.abs(arrays["rpy"][:, 0]))),
        "max_abs_pitch_rad": float(np.max(np.abs(arrays["rpy"][:, 1]))),
        "max_contact_force_n": float(np.max(peak_contact_force)),
        "ground_max_contact_force_n": float(np.max(ground_peak_contact_force)),
        "max_joint_torque_nm": float(np.max(max_abs_torque)),
        "trajectory_file": os.path.basename(episode_path),
        "peak_contact_force_by_body_n": json.dumps(
            {
                name: float(peak_contact_force[index])
                for index, name in enumerate(body_names)
            },
            sort_keys=True,
        ),
        "ground_peak_contact_force_by_body_n": json.dumps(
            {
                name: float(ground_peak_contact_force[index])
                for index, name in enumerate(body_names)
            },
            sort_keys=True,
        ),
        "ground_contact_impulse_by_body_ns": json.dumps(
            {
                name: float(ground_contact_impulse[index])
                for index, name in enumerate(body_names)
            },
            sort_keys=True,
        ),
        "ground_post_fall_peak_contact_force_by_body_n": json.dumps(
            {
                name: float(ground_impact_peak_force[index])
                for index, name in enumerate(body_names)
            },
            sort_keys=True,
        ),
        "ground_post_fall_contact_impulse_by_body_ns": json.dumps(
            {
                name: float(ground_impact_contact_impulse[index])
                for index, name in enumerate(body_names)
            },
            sort_keys=True,
        ),
        "contact_impulse_by_body_ns": json.dumps(
            {
                name: float(contact_impulse[index])
                for index, name in enumerate(body_names)
            },
            sort_keys=True,
        ),
        "post_fall_peak_contact_force_by_body_n": json.dumps(
            {
                name: float(impact_peak_force[index])
                for index, name in enumerate(body_names)
            },
            sort_keys=True,
        ),
        "post_fall_contact_impulse_by_body_ns": json.dumps(
            {
                name: float(impact_contact_impulse[index])
                for index, name in enumerate(body_names)
            },
            sort_keys=True,
        ),
        "head_peak_contact_force_n": float(
            peak_contact_force[body_names.index("head_link")]
        ),
        "head_post_fall_peak_contact_force_n": float(
            impact_peak_force[body_names.index("head_link")]
        ),
        "head_contact_impulse_ns": float(
            contact_impulse[body_names.index("head_link")]
        ),
        "head_ground_contact": bool(
            ground_peak_contact_force[body_names.index("head_link")] > 0.0
        ),
        "head_ground_peak_force_n": float(
            ground_peak_contact_force[body_names.index("head_link")]
        ),
        "head_ground_contact_impulse_ns": float(
            ground_contact_impulse[body_names.index("head_link")]
        ),
        "head_post_fall_ground_peak_force_n": float(
            ground_impact_peak_force[body_names.index("head_link")]
        ),
        "head_post_fall_contact_impulse_ns": float(
            impact_contact_impulse[body_names.index("head_link")]
        ),
        "torso_peak_contact_force_n": float(
            peak_contact_force[body_names.index("torso_link")]
        ),
        "torso_post_fall_peak_contact_force_n": float(
            impact_peak_force[body_names.index("torso_link")]
        ),
        "torso_contact_impulse_ns": float(
            contact_impulse[body_names.index("torso_link")]
        ),
        "torso_ground_contact": bool(
            ground_peak_contact_force[body_names.index("torso_link")] > 0.0
        ),
        "torso_ground_peak_force_n": float(
            ground_peak_contact_force[body_names.index("torso_link")]
        ),
        "torso_ground_contact_impulse_ns": float(
            ground_contact_impulse[body_names.index("torso_link")]
        ),
        "torso_post_fall_ground_peak_force_n": float(
            ground_impact_peak_force[body_names.index("torso_link")]
        ),
        "torso_post_fall_contact_impulse_ns": float(
            impact_contact_impulse[body_names.index("torso_link")]
        ),
        "left_hand_peak_contact_force_n": float(
            peak_contact_force[body_names.index("left_rubber_hand")]
        ),
        "right_hand_peak_contact_force_n": float(
            peak_contact_force[body_names.index("right_rubber_hand")]
        ),
        "left_hand_ground_peak_force_n": float(
            ground_peak_contact_force[body_names.index("left_rubber_hand")]
        ),
        "right_hand_ground_peak_force_n": float(
            ground_peak_contact_force[body_names.index("right_rubber_hand")]
        ),
        "hand_ground_contact": bool(
            ground_peak_contact_force[body_names.index("left_rubber_hand")] > 0.0
            or ground_peak_contact_force[body_names.index("right_rubber_hand")] > 0.0
        ),
        "hand_ground_peak_force_n": float(
            max(
                ground_peak_contact_force[body_names.index("left_rubber_hand")],
                ground_peak_contact_force[body_names.index("right_rubber_hand")],
            )
        ),
    }
    if not include_ground_contact:
        for key in row:
            if "ground" in key and key != "ground_contact_pairs_recorded":
                row[key] = ""
    return row


def main():
    args, eval_args = parse_args()
    include_ground_contact = not eval_args.skip_ground_contact_pairs
    if args.use_gpu_pipeline and include_ground_contact:
        raise ValueError(
            "Ground contact-pair recording requires --pipeline=cpu; "
            "use --skip-ground-contact-pairs for GPU-pipeline video"
        )
    if not include_ground_contact:
        print(
            "Ground contact-pair metrics disabled; ground-specific CSV fields "
            "will be blank.",
            flush=True,
        )
    if args.task not in ("g1_nominal29", "g1_safefall"):
        raise ValueError("Use --task=g1_nominal29 or --task=g1_safefall")

    _, train_cfg = task_registry.get_cfgs(name=args.task)
    run_dir = os.path.join(
        LEGGED_GYM_ROOT_DIR,
        "logs",
        train_cfg.runner.experiment_name,
        eval_args.run,
    )
    checkpoint_path = os.path.join(
        run_dir, "model_{}.pt".format(eval_args.checkpoint)
    )
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            "Nominal policy checkpoint does not exist: {}".format(checkpoint_path)
        )

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.env.num_envs = 1
    env_cfg.env.episode_length_s = eval_args.max_duration_seconds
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
    env_cfg.external_push.enabled = True
    env_cfg.external_push.deterministic_reset = True

    env, _ = task_registry.make_env(
        name=args.task,
        args=args,
        env_cfg=env_cfg,
    )
    if env.num_dofs != 29 or env.num_actions != 29:
        raise RuntimeError(
            "Expected 29 DOFs/actions, got {}/{}".format(
                env.num_dofs, env.num_actions
            )
        )

    train_cfg.runner.resume = False
    runner, _ = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=args,
        train_cfg=train_cfg,
        log_root=None,
    )
    runner.load(checkpoint_path, load_optimizer=False)
    policy = runner.get_inference_policy(device=env.device)

    body_names = env.gym.get_actor_rigid_body_names(
        env.envs[0], env.actor_handles[0]
    )
    dof_names = list(env.dof_names)
    conditions = make_conditions(eval_args.push_forces_n)
    if eval_args.output_dir:
        output_dir = os.path.abspath(eval_args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(
            LEGGED_GYM_ROOT_DIR,
            "logs",
            train_cfg.runner.experiment_name,
            "push_data",
            "checkpoint_{}_seed{}_{}".format(
                eval_args.checkpoint,
                args.seed if args.seed is not None else train_cfg.seed,
                timestamp,
            ),
        )
    os.makedirs(output_dir, exist_ok=True)
    video_recorder = (
        G1GifRecorder(env) if eval_args.record_video else None
    )

    rows = []
    episode_number = 0
    base_seed = args.seed if args.seed is not None else train_cfg.seed
    for condition_name, push_force_n, push_direction_xy in conditions:
        for replicate in range(eval_args.episodes_per_condition):
            episode_number += 1
            row = collect_episode(
                env=env,
                policy=policy,
                condition_name=condition_name,
                push_force_n=push_force_n,
                push_direction_xy=push_direction_xy,
                episode_number=episode_number,
                seed=base_seed + episode_number,
                eval_args=eval_args,
                output_dir=output_dir,
                body_names=body_names,
                dof_names=dof_names,
                include_ground_contact=include_ground_contact,
                video_recorder=video_recorder,
            )
            row["checkpoint"] = eval_args.checkpoint
            row["seed"] = base_seed + episode_number
            row["replicate"] = replicate + 1
            rows.append(row)
            print(
                "episode={episode} condition={condition} outcome={outcome} "
                "duration={duration_seconds:.2f}s peak_contact={max_contact_force_n:.1f}N".format(
                    **row
                ),
                flush=True,
            )

    summary_path = os.path.join(output_dir, "episodes.csv")
    with open(summary_path, "w", newline="") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    high_force_rows = [
        row
        for row in rows
        if row["push_force_n"] >= eval_args.failure_force_threshold_n
    ]
    high_force_conditions = {}
    for row in high_force_rows:
        stats = high_force_conditions.setdefault(row["condition"], [])
        stats.append(row["fallen"])
    insufficient_conditions = [
        condition
        for condition, fall_results in high_force_conditions.items()
        if sum(fall_results) / float(len(fall_results)) < eval_args.min_fall_rate
    ]
    if insufficient_conditions:
        raise RuntimeError(
            "High-force conditions did not meet the required fall rate {:.2f}: {}".format(
                eval_args.min_fall_rate, ", ".join(sorted(insufficient_conditions))
            )
        )
    print(
        "Force-push data complete: episodes={}, task={}, checkpoint={}, output={}".format(
            len(rows), args.task, checkpoint_path, output_dir
        )
    )
    print("Episode summary: {}".format(summary_path))


if __name__ == "__main__":
    main()
