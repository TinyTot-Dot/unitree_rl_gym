from legged_gym.envs.g1.g1_nominal29_config import (
    G1Nominal29Cfg,
    G1Nominal29CfgPPO,
)


class G1TripCfg(G1Nominal29Cfg):
    class env(G1Nominal29Cfg.env):
        episode_length_s = 6.0

    class trip:
        obstacle_height = 0.10
        obstacle_length = 0.08
        obstacle_width = 0.8
        obstacle_x = -0.25
        deterministic_start = True
        contact_normal_xy_threshold = 0.5
        contact_x_tolerance = 0.20
        min_horizontal_force_n = 20.0


class G1TripCfgPPO(G1Nominal29CfgPPO):
    class runner(G1Nominal29CfgPPO.runner):
        experiment_name = "g1_nominal29"
