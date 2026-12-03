from legged_gym.envs.g1.g1_config import G1RoughCfg, G1RoughCfgPPO


class G1Nominal29Cfg(G1RoughCfg):
    class env(G1RoughCfg.env):
        num_observations = 98
        num_privileged_obs = 101
        num_actions = 29
        episode_length_s = 20.0

    class init_state(G1RoughCfg.init_state):
        default_joint_angles = {
            "left_hip_yaw_joint": 0.0,
            "left_hip_roll_joint": 0.0,
            "left_hip_pitch_joint": -0.1,
            "left_knee_joint": 0.3,
            "left_ankle_pitch_joint": -0.2,
            "left_ankle_roll_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "right_hip_roll_joint": 0.0,
            "right_hip_pitch_joint": -0.1,
            "right_knee_joint": 0.3,
            "right_ankle_pitch_joint": -0.2,
            "right_ankle_roll_joint": 0.0,
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
            "left_shoulder_pitch_joint": 0.2,
            "left_shoulder_roll_joint": 0.2,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 0.6,
            "left_wrist_roll_joint": 0.0,
            "left_wrist_pitch_joint": 0.0,
            "left_wrist_yaw_joint": 0.0,
            "right_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": 0.6,
            "right_wrist_roll_joint": 0.0,
            "right_wrist_pitch_joint": 0.0,
            "right_wrist_yaw_joint": 0.0,
        }

    class asset(G1RoughCfg.asset):
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/g1_description/g1_29dof.urdf"
        name = "g1_nominal29"
        collapse_fixed_joints = False
        terminate_after_contacts_on = []

    class control(G1RoughCfg.control):
        stiffness = {
            "hip_yaw": 100.0,
            "hip_roll": 100.0,
            "hip_pitch": 100.0,
            "knee": 150.0,
            "ankle": 40.0,
            "waist_yaw": 100.0,
            "waist_roll": 100.0,
            "waist_pitch": 100.0,
            "shoulder": 40.0,
            "elbow": 40.0,
            "wrist": 10.0,
        }
        damping = {
            "hip_yaw": 2.0,
            "hip_roll": 2.0,
            "hip_pitch": 2.0,
            "knee": 4.0,
            "ankle": 2.0,
            "waist_yaw": 2.0,
            "waist_roll": 2.0,
            "waist_pitch": 2.0,
            "shoulder": 2.0,
            "elbow": 2.0,
            "wrist": 1.0,
        }

    class rewards(G1RoughCfg.rewards):
        base_height_target = 0.78

    class external_push:
        enabled = False
        force_range_n = [300.0, 700.0]
        duration_range_s = [0.08, 0.15]
        onset_range_s = [0.5, 1.0]
        random_direction = True
        direction_xy = [1.0, 0.0]
        deterministic_reset = False


class G1Nominal29CfgPPO(G1RoughCfgPPO):
    class policy(G1RoughCfgPPO.policy):
        actor_hidden_dims = [256, 256, 128]
        critic_hidden_dims = [256, 256, 128]

    class runner(G1RoughCfgPPO.runner):
        policy_class_name = "ActorCritic"
        num_steps_per_env = 24
        experiment_name = "g1_nominal29"
        max_iterations = 10000
