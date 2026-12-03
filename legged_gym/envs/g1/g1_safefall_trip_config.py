from legged_gym.envs.g1.g1_safefall_config import (
    G1SafeFallCfg,
    G1SafeFallCfgPPO,
)


class G1SafeFallTripCfg(G1SafeFallCfg):
    class trip:
        obstacle_height = 0.30
        obstacle_length = 0.08
        obstacle_width = 0.8
        obstacle_x = -0.25
        deterministic_start = True
        contact_normal_xy_threshold = 0.5
        contact_x_tolerance = 0.20
        min_horizontal_force_n = 20.0

    class external_push(G1SafeFallCfg.external_push):
        enabled = True

    class rewards(G1SafeFallCfg.rewards):
        class scales(G1SafeFallCfg.rewards.scales):
            tracking_lin_vel = 1.0
            tracking_ang_vel = 0.0


class G1SafeFallTripCfgPPO(G1SafeFallCfgPPO):
    class runner(G1SafeFallCfgPPO.runner):
        experiment_name = "g1_safefall"
