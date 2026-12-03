
from legged_gym.envs.base.legged_robot import LeggedRobot

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil
import torch

class G1Robot(LeggedRobot):
    
    def _get_noise_scale_vec(self, cfg):
        """ Sets a vector used to scale the noise added to the observations.
            [NOTE]: Must be adapted when changing the observations structure

        Args:
            cfg (Dict): Environment config file

        Returns:
            [torch.Tensor]: Vector of scales used to multiply a uniform distribution in [-1, 1]
        """
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec[:3] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[3:6] = noise_scales.gravity * noise_level
        noise_vec[6:9] = 0. # commands
        noise_vec[9:9+self.num_actions] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        noise_vec[9+self.num_actions:9+2*self.num_actions] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        noise_vec[9+2*self.num_actions:9+3*self.num_actions] = 0. # previous actions
        noise_vec[9+3*self.num_actions:9+3*self.num_actions+2] = 0. # sin/cos phase
        
        return noise_vec

    def _init_foot(self):
        self.feet_num = len(self.feet_indices)
        
        rigid_body_state = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_state)
        self.rigid_body_states_view = self.rigid_body_states.view(self.num_envs, -1, 13)
        self.feet_state = self.rigid_body_states_view[:, self.feet_indices, :]
        self.feet_pos = self.feet_state[:, :, :3]
        self.feet_vel = self.feet_state[:, :, 7:10]
        
    def _init_buffers(self):
        super()._init_buffers()
        self._init_external_push()
        self._init_foot()

    def _init_external_push(self):
        push_cfg = getattr(self.cfg, "external_push", None)
        if push_cfg is None or not push_cfg.enabled:
            self.external_push_enabled = False
            return

        for field_name in ("force_range_n", "duration_range_s", "onset_range_s"):
            bounds = getattr(push_cfg, field_name)
            if (
                len(bounds) != 2
                or not all(np.isfinite(value) for value in bounds)
                or bounds[0] < 0.0
                or bounds[1] < bounds[0]
            ):
                raise ValueError(
                    "External push {} must be a finite, non-negative ordered pair".format(
                        field_name
                    )
                )
        if push_cfg.duration_range_s[0] <= 0.0:
            raise ValueError("External push durations must be positive")
        if not push_cfg.random_direction:
            direction_xy = np.asarray(push_cfg.direction_xy, dtype=np.float64)
            if (
                direction_xy.shape != (2,)
                or not np.all(np.isfinite(direction_xy))
                or np.linalg.norm(direction_xy) == 0.0
            ):
                raise ValueError(
                    "A fixed external push direction must be a finite nonzero 2D vector"
                )

        self.external_push_enabled = True
        self.external_push_force = torch.zeros(
            self.num_envs * self.num_bodies, 3, dtype=torch.float, device=self.device
        )
        self.external_push_torque = torch.zeros_like(self.external_push_force)
        self.external_push_body_indices = torch.tensor(
            [
                self.gym.get_actor_rigid_body_index(
                    self.envs[env_id],
                    self.actor_handles[env_id],
                    0,
                    gymapi.DOMAIN_SIM,
                )
                for env_id in range(self.num_envs)
            ],
            dtype=torch.long,
            device=self.device,
        )
        self.external_push_vectors = torch.zeros(
            self.num_envs, 3, dtype=torch.float, device=self.device
        )
        self.external_push_start = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.external_push_duration = torch.ones(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._schedule_external_push(torch.arange(self.num_envs, device=self.device))

    def _schedule_external_push(self, env_ids):
        if not self.external_push_enabled or len(env_ids) == 0:
            return

        push_cfg = self.cfg.external_push
        count = len(env_ids)
        force_min, force_max = push_cfg.force_range_n
        duration_min, duration_max = push_cfg.duration_range_s
        onset_min, onset_max = push_cfg.onset_range_s
        magnitude = torch_rand_float(
            force_min, force_max, (count, 1), device=self.device
        ).squeeze(1)
        if push_cfg.random_direction:
            direction = torch.rand(count, device=self.device) * (2.0 * np.pi)
            direction_xy = torch.stack(
                (torch.cos(direction), torch.sin(direction)), dim=1
            )
        else:
            direction_xy = torch.as_tensor(
                push_cfg.direction_xy, dtype=torch.float, device=self.device
            ).reshape(1, 2)
            direction_xy = direction_xy / torch.clamp(
                torch.norm(direction_xy, dim=1, keepdim=True), min=1e-8
            )
            direction_xy = direction_xy.repeat(count, 1)
        self.external_push_vectors[env_ids, :2] = direction_xy * magnitude.unsqueeze(1)
        self.external_push_vectors[env_ids, 2] = 0.0
        onset = torch_rand_float(
            onset_min, onset_max, (count, 1), device=self.device
        ).squeeze(1)
        duration = torch_rand_float(
            duration_min, duration_max, (count, 1), device=self.device
        ).squeeze(1)
        self.external_push_start[env_ids] = torch.ceil(onset / self.dt).long()
        self.external_push_duration[env_ids] = torch.clamp(
            torch.ceil(duration / self.dt).long(), min=1
        )

    def _pre_physics_step(self):
        if not self.external_push_enabled:
            return

        self.external_push_force.zero_()
        step = self.episode_length_buf
        active = (step >= self.external_push_start) & (
            step < self.external_push_start + self.external_push_duration
        )
        active_env_ids = active.nonzero(as_tuple=False).flatten()
        if len(active_env_ids):
            body_indices = self.external_push_body_indices[active_env_ids]
            self.external_push_force[body_indices] = self.external_push_vectors[
                active_env_ids
            ]
        self.gym.apply_rigid_body_force_tensors(
            self.sim,
            gymtorch.unwrap_tensor(self.external_push_force),
            gymtorch.unwrap_tensor(self.external_push_torque),
            gymapi.ENV_SPACE,
        )

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        self._schedule_external_push(env_ids)

    def _reset_dofs(self, env_ids):
        push_cfg = getattr(self.cfg, "external_push", None)
        if push_cfg is None or not push_cfg.deterministic_reset:
            return super()._reset_dofs(env_ids)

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
        push_cfg = getattr(self.cfg, "external_push", None)
        if push_cfg is None or not push_cfg.deterministic_reset:
            return

        self.root_states[env_ids, 7:13] = 0.0
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

    def update_feet_state(self):
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        
        self.feet_state = self.rigid_body_states_view[:, self.feet_indices, :]
        self.feet_pos = self.feet_state[:, :, :3]
        self.feet_vel = self.feet_state[:, :, 7:10]
        
    def _post_physics_step_callback(self):
        self.update_feet_state()

        period = 0.8
        offset = 0.5
        self.phase = (self.episode_length_buf * self.dt) % period / period
        self.phase_left = self.phase
        self.phase_right = (self.phase + offset) % 1
        self.leg_phase = torch.cat([self.phase_left.unsqueeze(1), self.phase_right.unsqueeze(1)], dim=-1)
        
        return super()._post_physics_step_callback()
    
    
    def compute_observations(self):
        """ Computes observations
        """
        sin_phase = torch.sin(2 * np.pi * self.phase ).unsqueeze(1)
        cos_phase = torch.cos(2 * np.pi * self.phase ).unsqueeze(1)
        self.obs_buf = torch.cat((  self.base_ang_vel  * self.obs_scales.ang_vel,
                                    self.projected_gravity,
                                    self.commands[:, :3] * self.commands_scale,
                                    (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                    self.dof_vel * self.obs_scales.dof_vel,
                                    self.actions,
                                    sin_phase,
                                    cos_phase
                                    ),dim=-1)
        self.privileged_obs_buf = torch.cat((  self.base_lin_vel * self.obs_scales.lin_vel,
                                    self.base_ang_vel  * self.obs_scales.ang_vel,
                                    self.projected_gravity,
                                    self.commands[:, :3] * self.commands_scale,
                                    (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                    self.dof_vel * self.obs_scales.dof_vel,
                                    self.actions,
                                    sin_phase,
                                    cos_phase
                                    ),dim=-1)
        # add perceptive inputs if not blind
        # add noise if needed
        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec

        
    def _reward_contact(self):
        res = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        for i in range(self.feet_num):
            is_stance = self.leg_phase[:, i] < 0.55
            contact = self.contact_forces[:, self.feet_indices[i], 2] > 1
            res += ~(contact ^ is_stance)
        return res
    
    def _reward_feet_swing_height(self):
        contact = torch.norm(self.contact_forces[:, self.feet_indices, :3], dim=2) > 1.
        pos_error = torch.square(self.feet_pos[:, :, 2] - 0.08) * ~contact
        return torch.sum(pos_error, dim=(1))
    
    def _reward_alive(self):
        # Reward for staying alive
        return 1.0
    
    def _reward_contact_no_vel(self):
        # Penalize contact with no velocity
        contact = torch.norm(self.contact_forces[:, self.feet_indices, :3], dim=2) > 1.
        contact_feet_vel = self.feet_vel * contact.unsqueeze(-1)
        penalize = torch.square(contact_feet_vel[:, :, :3])
        return torch.sum(penalize, dim=(1,2))
    
    def _reward_hip_pos(self):
        return torch.sum(torch.square(self.dof_pos[:,[1,2,7,8]]), dim=1)
    