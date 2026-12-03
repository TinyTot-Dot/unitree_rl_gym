import torch

from legged_gym.envs.g1.g1_env import G1Robot


class G1SafeFallRobot(G1Robot):
    history_length = 5
    actor_frame_size = 95
    critic_frame_size = 101

    def _init_buffers(self):
        if self.cfg.noise.add_noise:
            raise ValueError("SafeFall observation noise is not implemented yet")
        super()._init_buffers()
        if self.num_dofs != 29 or self.num_actions != 29:
            raise ValueError(
                "SafeFall requires 29 actuated joints; found {} joints and {} actions".format(
                    self.num_dofs, self.num_actions
                )
            )
        self.head_index = self._body_index("head_link")
        self.torso_index = self._body_index("torso_link")
        self.hand_indices = torch.tensor(
            [
                self._body_index("left_rubber_hand"),
                self._body_index("right_rubber_hand"),
            ],
            dtype=torch.long,
            device=self.device,
        )

        self.obs_history_buf = torch.zeros(
            self.num_envs,
            self.history_length,
            self.actor_frame_size,
            dtype=torch.float,
            device=self.device,
        )
        self.privileged_obs_history_buf = torch.zeros(
            self.num_envs,
            self.history_length,
            self.critic_frame_size,
            dtype=torch.float,
            device=self.device,
        )

    def _get_noise_scale_vec(self, cfg):
        return torch.zeros_like(self.obs_buf[0])

    def check_termination(self):
        self.time_out_buf = self.episode_length_buf >= self.max_episode_length
        self.reset_buf[:] = self.time_out_buf

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        if len(env_ids) > 0 and hasattr(self, "obs_history_buf"):
            self.obs_history_buf[env_ids] = 0.0
            self.privileged_obs_history_buf[env_ids] = 0.0

    def _body_index(self, body_name):
        body_index = self.gym.find_actor_rigid_body_handle(
            self.envs[0], self.actor_handles[0], body_name
        )
        if body_index < 0:
            raise RuntimeError("Required impact body not found: {}".format(body_name))
        return body_index

    def compute_observations(self):
        actor_frame = torch.cat(
            (
                self.rpy[:, :2],
                self.base_ang_vel * self.obs_scales.ang_vel,
                self.projected_gravity,
                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                self.dof_vel * self.obs_scales.dof_vel,
                self.last_actions,
            ),
            dim=-1,
        )
        critic_frame = torch.cat(
            (
                actor_frame,
                self.root_states[:, :3],
                self.root_states[:, 7:10],
            ),
            dim=-1,
        )
        if actor_frame.shape[1] != self.actor_frame_size:
            raise RuntimeError(
                "Expected {} actor features, got {}".format(
                    self.actor_frame_size, actor_frame.shape[1]
                )
            )
        if critic_frame.shape[1] != self.critic_frame_size:
            raise RuntimeError(
                "Expected {} critic features, got {}".format(
                    self.critic_frame_size, critic_frame.shape[1]
                )
            )

        self.obs_history_buf = torch.roll(
            self.obs_history_buf, shifts=-1, dims=1
        )
        self.privileged_obs_history_buf = torch.roll(
            self.privileged_obs_history_buf, shifts=-1, dims=1
        )
        self.obs_history_buf[:, -1] = actor_frame
        self.privileged_obs_history_buf[:, -1] = critic_frame
        self.obs_buf = self.obs_history_buf.flatten(start_dim=1)
        self.privileged_obs_buf = self.privileged_obs_history_buf.flatten(start_dim=1)

    def _reward_recovery_upright(self):
        tilt_squared = torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)
        return torch.exp(-5.0 * tilt_squared)

    def _reward_recovery_height(self):
        target = self.cfg.rewards.base_height_target
        return torch.clamp(self.root_states[:, 2] / target, min=0.0, max=1.0)

    def _reward_unrecovered(self):
        tilt = torch.norm(self.projected_gravity[:, :2], dim=1)
        return torch.logical_or(self.root_states[:, 2] < 0.55, tilt > 0.65).float()

    def _normalized_body_impact(self, body_indices):
        forces = torch.norm(self.contact_forces[:, body_indices, :], dim=-1)
        return torch.sum(torch.clamp(forces / 500.0, min=0.0, max=3.0), dim=1)

    def _reward_head_impact(self):
        return self._normalized_body_impact([self.head_index])

    def _reward_torso_impact(self):
        return self._normalized_body_impact([self.torso_index])

    def _reward_hand_impact(self):
        return self._normalized_body_impact(self.hand_indices)
