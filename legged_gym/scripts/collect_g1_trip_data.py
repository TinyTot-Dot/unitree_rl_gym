import argparse
import csv
from datetime import datetime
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
    parser.add_argument("--obstacle-height", type=float, required=True)
    parser.add_argument("--obstacle-x", type=float, default=-0.25)
    parser.add_argument("--obstacle-length", type=float, default=0.08)
    parser.add_argument("--obstacle-width", type=float, default=0.8)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--command-x", type=float, default=0.5)
    parser.add_argument("--max-duration-seconds", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--require-trip-contact", action="store_true")
    parser.add_argument("--min-fall-rate", type=float, default=0.0)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--skip-ground-contact-pairs", action="store_true")
    parser.add_argument("--output-dir", default=None)
    eval_args, remaining_args = parser.parse_known_args()

    if eval_args.checkpoint < 0:
        parser.error("--checkpoint must be a non-negative integer")
    if not np.isfinite(eval_args.obstacle_height) or not (
        0.0 <= eval_args.obstacle_height <= 0.30
    ):
        parser.error("--obstacle-height must be between 0 and 0.30 meters")
    if not np.isfinite(eval_args.obstacle_x):
        parser.error("--obstacle-x must be finite")
    if not np.isfinite(eval_args.obstacle_length) or eval_args.obstacle_length <= 0:
        parser.error("--obstacle-length must be finite and positive")
    if not np.isfinite(eval_args.obstacle_width) or eval_args.obstacle_width <= 0:
        parser.error("--obstacle-width must be finite and positive")
    if eval_args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if not np.isfinite(eval_args.min_fall_rate) or not (
        0.0 <= eval_args.min_fall_rate <= 1.0
    ):
        parser.error("--min-fall-rate must be between 0 and 1")
    if not np.isfinite(eval_args.command_x):
        parser.error("--command-x must be finite")
    if (
        not np.isfinite(eval_args.max_duration_seconds)
        or eval_args.max_duration_seconds <= 0.0
    ):
        parser.error("--max-duration-seconds must be finite and positive")

    if eval_args.record_video:
        remaining_args.append("--render_offscreen")
    sys.argv = [sys.argv[0]] + remaining_args
    return get_args(), eval_args


def to_numpy(tensor):
    return tensor.detach().cpu().numpy().copy()


def trip_contact_forces(env):
    max_force = 0.0
    contacting_body = -1
    contact_normal = np.zeros(3, dtype=np.float32)
    lower_x = (
        env.trip_obstacle_x
        - env.trip_obstacle_length / 2.0
        - env.trip_contact_x_tolerance
    )
    upper_x = (
        env.trip_obstacle_x
        + env.trip_obstacle_length / 2.0
        + env.trip_contact_x_tolerance
    )
    y_min = -env.trip_obstacle_width / 2.0 - 0.1
    y_max = env.trip_obstacle_width / 2.0 + 0.1
    for body_index in env.trip_candidate_indices.tolist():
        position = env.rigid_body_states_view[0, body_index, :3]
        x, y, z = (float(value.item()) for value in position)
        if not (lower_x <= x <= upper_x and y_min <= y <= y_max):
            continue
        if not (0.02 <= z <= env.trip_obstacle_height + 0.18):
            continue

        force_vector = env.contact_forces[0, body_index, :]
        horizontal_force = float(torch.norm(force_vector[:2]).item())
        vertical_force = abs(float(force_vector[2].item()))
        if horizontal_force < env.trip_min_horizontal_force:
            continue
        if horizontal_force < env.trip_contact_normal_xy_threshold * max(
            vertical_force, 1.0
        ):
            continue
        if horizontal_force > max_force:
            max_force = horizontal_force
            contacting_body = body_index
            normal = force_vector[:2] / torch.clamp(
                torch.norm(force_vector[:2]), min=1e-8
            )
            contact_normal = np.asarray(
                [normal[0].item(), normal[1].item(), 0.0], dtype=np.float32
            )

    return max_force > 0.0, max_force, contacting_body, contact_normal


def capture_state(env, include_ground_contact=True):
    state = {
        "root_state": to_numpy(env.root_states[0]),
        "rpy": to_numpy(env.rpy[0]),
        "dof_position": to_numpy(env.dof_pos[0]),
        "dof_velocity": to_numpy(env.dof_vel[0]),
        "torque": to_numpy(env.torques[0]),
        "contact_force": to_numpy(env.contact_forces[0]),
        "command": to_numpy(env.commands[0]),
    }
    if include_ground_contact:
        state["ground_contact_force"] = ground_contact_forces(env)
    return state


def collect_episode(
    env,
    policy,
    episode,
    seed,
    eval_args,
    output_dir,
    body_names,
    dof_names,
    include_ground_contact,
    video_recorder=None,
):
    set_seed(seed)
    observations, _ = env.reset()
    initial_episode_step = int(env.episode_length_buf[0].item())
    video_path = None
    if video_recorder is not None:
        video_path = os.path.join(
            output_dir, "trip_episode_{:04d}.gif".format(episode)
        )
        video_recorder.begin_episode(env.dt)

    trajectory = {
        "time_seconds": [],
        "observations": [],
        "actions": [],
        "root_states": [],
        "rpy": [],
        "dof_positions": [],
        "dof_velocities": [],
        "torques": [],
        "contact_forces": [],
        "commands": [],
        "trip_contact": [],
        "trip_contact_force": [],
        "trip_contact_body_index": [],
        "trip_contact_normal": [],
        "fallen": [],
        "timeout": [],
    }
    if include_ground_contact:
        trajectory["ground_contact_forces"] = []
    terminal_state = {}
    contact_state = {}
    original_check_termination = env.check_termination

    def check_termination_and_capture():
        original_check_termination()
        if video_recorder is not None:
            video_recorder.capture()
        hit, force, foot_index, normal = trip_contact_forces(env)
        contact_state["hit"] = hit
        contact_state["force"] = force
        contact_state["body_index"] = foot_index
        contact_state["normal"] = normal
        if bool(env.reset_buf[0].item()):
            terminal_state["state"] = capture_state(env, include_ground_contact)
            terminal_state["timeout"] = bool(env.time_out_buf[0].item())

    env.check_termination = check_termination_and_capture
    max_steps = int(np.ceil(eval_args.max_duration_seconds / env.dt)) + 2
    timeout = False

    try:
        with torch.no_grad():
            for step in range(max_steps):
                observation = observations[0].detach().cpu().numpy().copy()
                actions = policy(observations)
                action = actions[0].detach().cpu().numpy().copy()
                observations, _, _, dones, _ = env.step(actions.detach())
                done = bool(dones[0].item())

                if done:
                    if "state" not in terminal_state or "hit" not in contact_state:
                        raise RuntimeError("Termination state was not captured")
                    state = terminal_state["state"]
                    timeout = terminal_state["timeout"]
                else:
                    state = capture_state(env, include_ground_contact)

                trajectory["time_seconds"].append(
                    (initial_episode_step + step + 1) * env.dt
                )
                trajectory["observations"].append(observation)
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
                trajectory["trip_contact"].append(bool(contact_state.get("hit", False)))
                trajectory["trip_contact_force"].append(
                    float(contact_state.get("force", 0.0))
                )
                trajectory["trip_contact_body_index"].append(
                    int(contact_state.get("body_index", -1))
                )
                trajectory["trip_contact_normal"].append(
                    contact_state.get("normal", np.zeros(3, dtype=np.float32))
                )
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

    arrays = {name: np.asarray(values) for name, values in trajectory.items()}
    if not len(arrays["actions"]):
        raise RuntimeError("Episode produced no transitions")

    trip_contact_indices = np.flatnonzero(arrays["trip_contact"])
    fell = bool(np.any(arrays["fallen"]))
    final_state = arrays["root_states"][-1]
    final_rpy = arrays["rpy"][-1]
    recovered = (
        final_state[2] >= 0.60
        and abs(final_rpy[0]) <= 0.35
        and abs(final_rpy[1]) <= 0.35
    )
    if fell and recovered:
        outcome = "fell_recovered"
    elif fell:
        outcome = "fell_unrecovered"
    elif timeout:
        outcome = "timeout_no_fall"
    else:
        outcome = "censored"

    output_path = os.path.join(output_dir, "trip_episode_{:04d}.npz".format(episode))
    np.savez_compressed(
        output_path,
        **arrays,
        body_names=np.asarray(body_names, dtype=str),
        dof_names=np.asarray(dof_names, dtype=str),
        checkpoint=np.asarray(eval_args.checkpoint),
        seed=np.asarray(seed),
        obstacle_height_m=np.asarray(eval_args.obstacle_height, dtype=np.float32),
        obstacle_x_m=np.asarray(eval_args.obstacle_x, dtype=np.float32),
        obstacle_length_m=np.asarray(eval_args.obstacle_length, dtype=np.float32),
        obstacle_width_m=np.asarray(eval_args.obstacle_width, dtype=np.float32),
        perturbation_model=np.asarray("static_triangle_mesh_obstacle"),
        contact_force_source=np.asarray("net_contact_force_tensor"),
        ground_contact_force_source=np.asarray(
            "rigid_contact_pair_normal_force_lambda_for_ground_body_index_minus_one; "
            "may_include_static_obstacle_mesh"
            if include_ground_contact
            else "not_recorded"
        ),
        dt=np.asarray(env.dt, dtype=np.float32),
    )

    contact_norms = np.linalg.norm(arrays["contact_forces"], axis=2)
    ground_contact_norms = (
        np.linalg.norm(arrays["ground_contact_forces"], axis=2)
        if include_ground_contact
        else np.zeros_like(contact_norms)
    )
    peak_force_by_body = contact_norms.max(axis=0)
    impulse_by_body = contact_norms.sum(axis=0) * env.dt
    ground_peak_force_by_body = ground_contact_norms.max(axis=0)
    ground_impulse_by_body = ground_contact_norms.sum(axis=0) * env.dt
    fall_indices = np.flatnonzero(arrays["fallen"])
    impact_contact_norms = (
        contact_norms[fall_indices[0] :]
        if fell
        else np.zeros((0, len(body_names)), dtype=np.float32)
    )
    impact_peak_force_by_body = (
        impact_contact_norms.max(axis=0)
        if fell
        else np.zeros(len(body_names), dtype=np.float32)
    )
    impact_impulse_by_body = impact_contact_norms.sum(axis=0) * env.dt
    ground_impact_contact_norms = (
        ground_contact_norms[fall_indices[0] :]
        if fell
        else np.zeros((0, len(body_names)), dtype=np.float32)
    )
    ground_impact_peak_force_by_body = (
        ground_impact_contact_norms.max(axis=0)
        if fell
        else np.zeros(len(body_names), dtype=np.float32)
    )
    ground_impact_impulse_by_body = ground_impact_contact_norms.sum(axis=0) * env.dt
    body_indices = {name: index for index, name in enumerate(body_names)}
    first_fall_step = int(fall_indices[0]) if fell else len(arrays["fallen"])

    def body_metric(body_name, values):
        body_index = body_indices.get(body_name)
        return float(values[body_index]) if body_index is not None else ""

    row = {
        "episode": episode,
        "seed": seed,
        "checkpoint": eval_args.checkpoint,
        "obstacle_height_m": eval_args.obstacle_height,
        "obstacle_x_m": eval_args.obstacle_x,
        "obstacle_length_m": eval_args.obstacle_length,
        "obstacle_width_m": eval_args.obstacle_width,
        "command_x_mps": eval_args.command_x,
        "outcome": outcome,
        "fell": fell,
        "recovered_at_end": recovered,
        "first_fall_seconds": (
            float(arrays["time_seconds"][np.flatnonzero(arrays["fallen"])[0]])
            if fell
            else ""
        ),
        "steps": len(arrays["actions"]),
        "duration_seconds": float(arrays["time_seconds"][-1]),
        "trip_contact_detected": bool(len(trip_contact_indices)),
        "first_trip_contact_seconds": (
            float(arrays["time_seconds"][trip_contact_indices[0]])
            if len(trip_contact_indices)
            else ""
        ),
        "trip_contact_count": int(len(trip_contact_indices)),
        "peak_trip_contact_force_n": float(np.max(arrays["trip_contact_force"])),
        "max_contact_force_n": float(np.max(contact_norms)),
        "max_ground_contact_force_n": float(np.max(ground_peak_force_by_body)),
        "ground_contact_pairs_recorded": include_ground_contact,
        "max_joint_torque_nm": float(np.max(np.abs(arrays["torques"]))),
        "max_abs_roll_rad": float(np.max(np.abs(arrays["rpy"][:, 0]))),
        "max_abs_pitch_rad": float(np.max(np.abs(arrays["rpy"][:, 1]))),
        "trajectory_file": os.path.basename(output_path),
        "video_file": os.path.basename(video_path) if video_path else "",
        "peak_contact_force_by_body_n": json.dumps(
            {
                name: float(value)
                for name, value in zip(body_names, peak_force_by_body)
            },
            sort_keys=True,
        ),
        "ground_peak_contact_force_by_body_n": json.dumps(
            {
                name: float(value)
                for name, value in zip(body_names, ground_peak_force_by_body)
            },
            sort_keys=True,
        ),
        "ground_contact_impulse_by_body_ns": json.dumps(
            {
                name: float(value)
                for name, value in zip(body_names, ground_impulse_by_body)
            },
            sort_keys=True,
        ),
        "ground_post_fall_peak_contact_force_by_body_n": json.dumps(
            {
                name: float(value)
                for name, value in zip(body_names, ground_impact_peak_force_by_body)
            },
            sort_keys=True,
        ),
        "ground_post_fall_contact_impulse_by_body_ns": json.dumps(
            {
                name: float(value)
                for name, value in zip(body_names, ground_impact_impulse_by_body)
            },
            sort_keys=True,
        ),
        "contact_impulse_by_body_ns": json.dumps(
            {
                name: float(value)
                for name, value in zip(body_names, impulse_by_body)
            },
            sort_keys=True,
        ),
        "post_fall_peak_contact_force_by_body_n": json.dumps(
            {
                name: float(value)
                for name, value in zip(body_names, impact_peak_force_by_body)
            },
            sort_keys=True,
        ),
        "post_fall_contact_impulse_by_body_ns": json.dumps(
            {
                name: float(value)
                for name, value in zip(body_names, impact_impulse_by_body)
            },
            sort_keys=True,
        ),
        "head_peak_contact_force_n": body_metric("head_link", peak_force_by_body),
        "head_ground_contact": body_metric("head_link", ground_peak_force_by_body) > 0.0,
        "head_ground_peak_force_n": body_metric("head_link", ground_peak_force_by_body),
        "head_ground_contact_impulse_ns": body_metric(
            "head_link", ground_impulse_by_body
        ),
        "head_post_fall_ground_peak_force_n": body_metric(
            "head_link", ground_impact_peak_force_by_body
        ),
        "head_post_fall_peak_contact_force_n": body_metric(
            "head_link", impact_peak_force_by_body
        ),
        "head_contact_impulse_ns": body_metric("head_link", impulse_by_body),
        "head_post_fall_contact_impulse_ns": body_metric(
            "head_link", impact_impulse_by_body
        ),
        "torso_peak_contact_force_n": body_metric("torso_link", peak_force_by_body),
        "torso_ground_contact": (
            body_metric("torso_link", ground_peak_force_by_body) > 0.0
        ),
        "torso_ground_peak_force_n": body_metric(
            "torso_link", ground_peak_force_by_body
        ),
        "torso_ground_contact_impulse_ns": body_metric(
            "torso_link", ground_impulse_by_body
        ),
        "torso_post_fall_ground_peak_force_n": body_metric(
            "torso_link", ground_impact_peak_force_by_body
        ),
        "torso_post_fall_peak_contact_force_n": body_metric(
            "torso_link", impact_peak_force_by_body
        ),
        "torso_contact_impulse_ns": body_metric("torso_link", impulse_by_body),
        "torso_post_fall_contact_impulse_ns": body_metric(
            "torso_link", impact_impulse_by_body
        ),
        "left_hand_peak_contact_force_n": body_metric(
            "left_rubber_hand", peak_force_by_body
        ),
        "right_hand_peak_contact_force_n": body_metric(
            "right_rubber_hand", peak_force_by_body
        ),
        "left_hand_ground_peak_force_n": body_metric(
            "left_rubber_hand", ground_peak_force_by_body
        ),
        "right_hand_ground_peak_force_n": body_metric(
            "right_rubber_hand", ground_peak_force_by_body
        ),
        "hand_ground_contact": (
            body_metric("left_rubber_hand", ground_peak_force_by_body) > 0.0
            or body_metric("right_rubber_hand", ground_peak_force_by_body) > 0.0
        ),
        "hand_ground_peak_force_n": max(
            body_metric("left_rubber_hand", ground_peak_force_by_body),
            body_metric("right_rubber_hand", ground_peak_force_by_body),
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
    task_to_policy = {
        "g1_trip": "g1_nominal29",
        "g1_safefall_trip": "g1_safefall",
    }
    if args.task not in task_to_policy:
        raise ValueError("Use --task=g1_trip or --task=g1_safefall_trip")
    policy_task = task_to_policy[args.task]

    _, train_cfg = task_registry.get_cfgs(name=policy_task)
    run_dir = os.path.join(
        LEGGED_GYM_ROOT_DIR,
        "logs",
        train_cfg.runner.experiment_name,
        args.load_run or eval_args.run,
    )
    checkpoint_path = os.path.join(
        run_dir, "model_{}.pt".format(eval_args.checkpoint)
    )
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError("Policy checkpoint does not exist: {}".format(checkpoint_path))

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.env.num_envs = 1
    env_cfg.env.episode_length_s = eval_args.max_duration_seconds
    env_cfg.terrain.mesh_type = "plane"
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.external_push.enabled = False
    env_cfg.noise.add_noise = False
    env_cfg.commands.heading_command = False
    env_cfg.commands.ranges.lin_vel_x = [eval_args.command_x, eval_args.command_x]
    env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
    env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]
    env_cfg.commands.ranges.heading = [0.0, 0.0]
    env_cfg.trip.obstacle_height = eval_args.obstacle_height
    env_cfg.trip.obstacle_x = eval_args.obstacle_x
    env_cfg.trip.obstacle_length = eval_args.obstacle_length
    env_cfg.trip.obstacle_width = eval_args.obstacle_width

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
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
    foot_indices = set(int(index) for index in env.feet_indices.tolist())
    if not foot_indices or max(foot_indices) >= len(body_names):
        raise RuntimeError("Foot rigid-body handles do not match the G1 body list")
    dof_names = list(env.dof_names)

    if eval_args.output_dir:
        output_dir = os.path.abspath(eval_args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(
            LEGGED_GYM_ROOT_DIR,
            "logs",
            train_cfg.runner.experiment_name,
            "trip_data",
            "checkpoint_{}_height_{:.3f}_seed{}_{}".format(
                eval_args.checkpoint,
                eval_args.obstacle_height,
                eval_args.seed,
                timestamp,
            ),
        )
    os.makedirs(output_dir, exist_ok=True)
    video_recorder = (
        G1GifRecorder(env) if eval_args.record_video else None
    )

    rows = []
    for episode in range(1, eval_args.episodes + 1):
        seed = eval_args.seed + episode - 1
        row = collect_episode(
            env=env,
            policy=policy,
            episode=episode,
            seed=seed,
            eval_args=eval_args,
            output_dir=output_dir,
            body_names=body_names,
            dof_names=dof_names,
            include_ground_contact=include_ground_contact,
            video_recorder=video_recorder,
        )
        rows.append(row)
        print(
            "episode={episode} height={obstacle_height_m:.3f}m outcome={outcome} "
            "obstacle_contact={trip_contact_detected} duration={duration_seconds:.2f}s".format(
                **row
            ),
            flush=True,
        )

    summary_path = os.path.join(output_dir, "episodes.csv")
    with open(summary_path, "w", newline="") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    contact_episodes = sum(row["trip_contact_detected"] for row in rows)
    fall_rate = sum(row["fell"] for row in rows) / float(len(rows))
    print(
        "Trip-data run complete: task={}, checkpoint={}, obstacle_height={:.3f}m, "
        "episodes={}, foot-obstacle contacts={}/{}, fall_rate={:.2f}, summary={}".format(
            args.task,
            eval_args.checkpoint,
            eval_args.obstacle_height,
            len(rows),
            contact_episodes,
            len(rows),
            fall_rate,
            summary_path,
        ),
        flush=True,
    )
    if eval_args.require_trip_contact and eval_args.obstacle_height > 0.0:
        if contact_episodes == 0:
            raise RuntimeError(
                "No foot-obstacle side contact was detected; inspect geometry and trajectory"
            )
    if fall_rate < eval_args.min_fall_rate:
        raise RuntimeError(
            "Observed fall rate {:.2f} is below required {:.2f}; "
            "increase trip severity or collect more calibration episodes".format(
                fall_rate, eval_args.min_fall_rate
            )
        )


if __name__ == "__main__":
    main()
