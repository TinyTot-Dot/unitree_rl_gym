import numpy as np

from isaacgym import gymapi, gymtorch
import torch

from legged_gym.envs.g1.g1_env import G1Robot
from legged_gym.envs.g1.g1_safefall_env import G1SafeFallRobot


def make_box_mesh(length, width, height):
    if not all(np.isfinite(value) and value > 0.0 for value in (length, width, height)):
        raise ValueError("Trip obstacle dimensions must be finite and positive")

    half_length = length / 2.0
    half_width = width / 2.0
    vertices = np.asarray(
        [
            [-half_length, -half_width, 0.0],
            [half_length, -half_width, 0.0],
            [half_length, half_width, 0.0],
            [-half_length, half_width, 0.0],
            [-half_length, -half_width, height],
            [half_length, -half_width, height],
            [half_length, half_width, height],
            [-half_length, half_width, height],
        ],
        dtype=np.float32,
    )
    triangles = np.asarray(
        [
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
            [0, 2, 1], [0, 3, 2],
        ],
        dtype=np.uint32,
    )
    return vertices, triangles


class G1TripObstacleMixin:
    def _create_ground_plane(self):
        super()._create_ground_plane()

        trip_cfg = self.cfg.trip
        height = float(trip_cfg.obstacle_height)
        if not np.isfinite(height) or height < 0.0 or height > 0.30:
            raise ValueError("Trip obstacle height must be between 0 and 0.30 meters")
        self.trip_obstacle_height = height
        self.trip_obstacle_x = float(trip_cfg.obstacle_x)
        self.trip_obstacle_width = float(trip_cfg.obstacle_width)
        self.trip_obstacle_length = float(trip_cfg.obstacle_length)
        self.trip_contact_normal_xy_threshold = float(
            trip_cfg.contact_normal_xy_threshold
        )
        self.trip_min_horizontal_force = float(trip_cfg.min_horizontal_force_n)
        self.trip_contact_x_tolerance = float(trip_cfg.contact_x_tolerance)
        if not np.isfinite(self.trip_obstacle_x):
            raise ValueError("Trip obstacle x position must be finite")
        if not np.isfinite(self.trip_obstacle_width) or self.trip_obstacle_width <= 0.0:
            raise ValueError("Trip obstacle width must be finite and positive")
        if not np.isfinite(self.trip_obstacle_length) or self.trip_obstacle_length <= 0.0:
            raise ValueError("Trip obstacle length must be finite and positive")
        if (
            not np.isfinite(self.trip_contact_normal_xy_threshold)
            or not 0.0 < self.trip_contact_normal_xy_threshold <= 1.0
        ):
            raise ValueError("Trip contact normal threshold must be in (0, 1]")
        if not np.isfinite(self.trip_contact_x_tolerance) or self.trip_contact_x_tolerance < 0:
            raise ValueError("Trip contact x tolerance must be finite and non-negative")
        if (
            not np.isfinite(self.trip_min_horizontal_force)
            or self.trip_min_horizontal_force <= 0.0
        ):
            raise ValueError("Trip horizontal contact force threshold must be positive")

    def _create_envs(self):
        super()._create_envs()
        body_names = self.gym.get_actor_rigid_body_names(
            self.envs[0], self.actor_handles[0]
        )
        candidate_names = (
            "knee_link",
            "ankle_pitch_link",
            "ankle_roll_link",
        )
        self.trip_candidate_indices = torch.tensor(
            [
                index
                for index, name in enumerate(body_names)
                if any(candidate in name for candidate in candidate_names)
            ],
            dtype=torch.long,
            device=self.device,
        )
        if self.trip_candidate_indices.numel() == 0:
            raise RuntimeError("No lower-leg rigid bodies found for trip detection")
        if self.trip_obstacle_height == 0.0:
            return

        vertices, triangles = make_box_mesh(
            self.trip_obstacle_length,
            self.trip_obstacle_width,
            self.trip_obstacle_height,
        )
        mesh_params = gymapi.TriangleMeshParams()
        mesh_params.nb_vertices = len(vertices)
        mesh_params.nb_triangles = len(triangles)
        mesh_params.static_friction = self.cfg.terrain.static_friction
        mesh_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        mesh_params.restitution = self.cfg.terrain.restitution
        for origin in self.env_origins:
            origin_xyz = origin.detach().cpu().tolist()
            mesh_params.transform.p = gymapi.Vec3(
                origin_xyz[0] + self.trip_obstacle_x,
                origin_xyz[1],
                origin_xyz[2],
            )
            self.gym.add_triangle_mesh(
                self.sim,
                vertices.reshape(-1),
                triangles.reshape(-1),
                mesh_params,
            )

    def _reset_dofs(self, env_ids):
        self.dof_pos[env_ids] = self.default_dof_pos
        self.dof_vel[env_ids] = 0.0
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

    def _reset_root_states(self, env_ids):
        super()._reset_root_states(env_ids)
        self.root_states[env_ids, 7:13] = 0.0
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )


class G1TripRobot(G1TripObstacleMixin, G1Robot):
    pass


class G1SafeFallTripRobot(G1TripObstacleMixin, G1SafeFallRobot):
    pass
