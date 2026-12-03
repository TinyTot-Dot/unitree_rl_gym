import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image


def parse_indices(value, length):
    if value is None:
        return np.unique(
            np.linspace(0, length - 1, num=min(5, length), dtype=int)
        )
    try:
        indices = np.asarray(
            [int(part.strip()) for part in value.split(",")], dtype=int
        )
    except ValueError as exc:
        raise ValueError("--frame-indices must be comma-separated integers") from exc
    if indices.size == 0:
        raise ValueError("--frame-indices cannot be empty")
    if np.any(indices < 0) or np.any(indices >= length):
        raise ValueError(
            "Frame indices must be between 0 and {}".format(length - 1)
        )
    return np.unique(indices)


def load_trajectory(path):
    with np.load(path, allow_pickle=False) as archive:
        required = ("root_states", "dof_positions", "dof_names")
        missing = [key for key in required if key not in archive]
        if missing:
            raise ValueError(
                "Trajectory is missing required arrays: {}".format(
                    ", ".join(missing)
                )
            )
        root_states = np.asarray(archive["root_states"], dtype=np.float64)
        dof_positions = np.asarray(archive["dof_positions"], dtype=np.float64)
        dof_names = [str(name) for name in archive["dof_names"]]
        if "time_seconds" in archive:
            times = np.asarray(archive["time_seconds"], dtype=np.float64)
        else:
            times = np.arange(len(root_states), dtype=np.float64)
        obstacle = {}
        for key in (
            "obstacle_height_m",
            "obstacle_x_m",
            "obstacle_length_m",
            "obstacle_width_m",
        ):
            if key in archive:
                obstacle[key] = float(np.asarray(archive[key]).item())

    if root_states.ndim != 2 or root_states.shape[1] < 7:
        raise ValueError("root_states must have shape (frames, at least 7)")
    if dof_positions.ndim != 2 or dof_positions.shape[0] != len(root_states):
        raise ValueError("dof_positions must align with root_states")
    if dof_positions.shape[1] != len(dof_names):
        raise ValueError("dof_names length must match dof_positions columns")
    if times.shape != (len(root_states),):
        raise ValueError("time_seconds must have one value per frame")
    if not len(root_states):
        raise ValueError("Trajectory contains no frames")
    if not (
        np.isfinite(root_states[:, :7]).all()
        and np.isfinite(dof_positions).all()
        and np.isfinite(times).all()
    ):
        raise ValueError("Trajectory contains non-finite pose values")
    return root_states, dof_positions, dof_names, times, obstacle


def set_model_pose(
    mujoco, model, data, root_state, dof_position, dof_names, joint_qpos_addresses
):
    free_joint_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint"
    )
    if free_joint_id < 0:
        raise ValueError("29-DoF model has no floating_base_joint")
    if model.jnt_type[free_joint_id] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("floating_base_joint must be a MuJoCo free joint")

    base_address = int(model.jnt_qposadr[free_joint_id])
    data.qpos[base_address : base_address + 3] = root_state[:3]
    data.qpos[base_address + 3 : base_address + 7] = root_state[[6, 3, 4, 5]]
    for name, position in zip(dof_names, dof_position):
        if name not in joint_qpos_addresses:
            raise ValueError("Trajectory joint {!r} is absent from the model".format(name))
        data.qpos[joint_qpos_addresses[name]] = position
    mujoco.mj_forward(model, data)


def main():
    parser = argparse.ArgumentParser(
        description="Render selected G1 29-DoF trajectory poses as PNG screenshots."
    )
    parser.add_argument("--trajectory", required=True, help="Collector .npz trajectory")
    parser.add_argument(
        "--model",
        default="resources/robots/g1_description/g1_29dof.xml",
        help="29-DoF MuJoCo XML model",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--frame-indices",
        default=None,
        help="Comma-separated frame indices; defaults to five evenly spaced frames",
    )
    parser.add_argument(
        "--gif",
        action="store_true",
        help="Render trajectory frames sampled at --fps and save an animated GIF",
    )
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--backend",
        choices=("egl", "osmesa", "glfw"),
        default=os.environ.get("MUJOCO_GL", "egl"),
        help="MuJoCo rendering backend (default: egl)",
    )
    args = parser.parse_args()

    if args.width < 1 or args.height < 1:
        parser.error("--width and --height must be positive")
    if args.fps < 1:
        parser.error("--fps must be positive")
    if args.gif and args.frame_indices is not None:
        parser.error("--gif renders every frame; do not combine it with --frame-indices")

    root_states, dof_positions, dof_names, times, obstacle = load_trajectory(
        args.trajectory
    )
    try:
        frame_indices = (
            np.unique(
                np.append(
                    np.searchsorted(
                        times,
                        np.arange(times[0], times[-1], 1.0 / args.fps),
                        side="left",
                    ).clip(0, len(times) - 1),
                    len(times) - 1,
                )
            )
            if args.gif
            else parse_indices(args.frame_indices, len(root_states))
        )
    except ValueError as exc:
        parser.error(str(exc))

    model_path = Path(args.model).resolve()
    if not model_path.is_file():
        raise FileNotFoundError("MuJoCo model not found: {}".format(model_path))
    output_dir = Path(args.output_dir or (Path(args.trajectory).resolve().parent / "screenshots"))
    output_dir.mkdir(parents=True, exist_ok=True)

    os.environ["MUJOCO_GL"] = args.backend
    try:
        import mujoco
    except ImportError as exc:
        raise RuntimeError(
            "Could not import MuJoCo. Load/install its runtime libraries first "
            "(the current environment reports: {}).".format(exc)
        ) from exc

    obstacle_height = obstacle.get("obstacle_height_m", 0.0)
    if not np.isfinite(obstacle_height) or obstacle_height < 0.0:
        raise ValueError("Trajectory obstacle height must be finite and non-negative")
    if obstacle_height > 0.0:
        obstacle_x = obstacle.get("obstacle_x_m")
        obstacle_length = obstacle.get("obstacle_length_m")
        obstacle_width = obstacle.get("obstacle_width_m")
        if any(value is None for value in (obstacle_x, obstacle_length, obstacle_width)):
            raise ValueError(
                "Trajectory has an obstacle height but is missing its position or dimensions"
            )
        if not all(
            np.isfinite(value) and value > 0.0
            for value in (obstacle_length, obstacle_width)
        ) or not np.isfinite(obstacle_x):
            raise ValueError("Trajectory obstacle position and dimensions are invalid")
        spec = mujoco.MjSpec()
        spec.from_file(str(model_path))
        spec.worldbody.add_geom(
            name="recorded_trip_obstacle",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[obstacle_x, 0.0, obstacle_height / 2.0],
            size=[obstacle_length / 2.0, obstacle_width / 2.0, obstacle_height / 2.0],
            rgba=[0.95, 0.24, 0.06, 1.0],
            contype=0,
            conaffinity=0,
        )
        model = spec.compile()
    else:
        model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    joint_qpos_addresses = {}
    for name in dof_names:
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        if joint_id < 0:
            raise ValueError("Trajectory joint {!r} is absent from the model".format(name))
        if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Trajectory DOF {!r} unexpectedly maps to a free joint".format(name))
        joint_qpos_addresses[name] = int(model.jnt_qposadr[joint_id])

    if model.nq != 7 + len(dof_names):
        raise ValueError(
            "Expected a floating-base model with {} scalar joints; model nq is {}".format(
                len(dof_names), model.nq
            )
        )

    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance = 3.0
    camera.azimuth = 135.0
    camera.elevation = -15.0

    gif_frames = []
    with mujoco.Renderer(model, height=args.height, width=args.width) as renderer:
        for index in frame_indices:
            index = int(index)
            set_model_pose(
                mujoco,
                model,
                data,
                root_states[index],
                dof_positions[index],
                dof_names,
                joint_qpos_addresses,
            )
            camera.lookat[:] = root_states[index, :3]
            if obstacle_height > 0.0:
                camera.lookat[0] += 0.35 * obstacle["obstacle_x_m"]
            renderer.update_scene(data, camera=camera)
            image = renderer.render()
            image_path = output_dir / "frame_{:05d}_{:.3f}s.png".format(
                index, times[index]
            )
            frame = Image.fromarray(image)
            frame.save(str(image_path))
            if args.gif:
                gif_frames.append(frame.copy())
            print("Saved {}".format(image_path), flush=True)
    if args.gif:
        gif_path = output_dir / (Path(args.trajectory).stem + ".gif")
        gif_frames[0].save(
            str(gif_path),
            format="GIF",
            save_all=True,
            append_images=gif_frames[1:],
            duration=max(1, int(round(1000.0 / args.fps))),
            loop=0,
            optimize=True,
        )
        print("Saved {}".format(gif_path), flush=True)


if __name__ == "__main__":
    main()
