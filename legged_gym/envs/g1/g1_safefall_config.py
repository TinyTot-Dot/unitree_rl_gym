from legged_gym.envs.g1.g1_config import G1RoughCfg, G1RoughCfgPPO


class G1SafeFallCfg(G1RoughCfg):
    class env(G1RoughCfg.env):
        num_observations = 475
        num_privileged_obs = 505
        num_actions = 29
        episode_length_s = 6.0

    class init_state(G1RoughCfg.init_state):
        pos = [0.0, 0.0, 0.8]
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
        name = "g1_safefall"
        collapse_fixed_joints = False
        foot_name = "ankle_roll"
        penalize_contacts_on = []
        terminate_after_contacts_on = []

    class commands(G1RoughCfg.commands):
        heading_command = False
        class ranges(G1RoughCfg.commands.ranges):
            lin_vel_x = [0.5, 0.5]
            lin_vel_y = [0.0, 0.0]
            ang_vel_yaw = [0.0, 0.0]
            heading = [0.0, 0.0]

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

    class domain_rand(G1RoughCfg.domain_rand):
        randomize_friction = False
        randomize_base_mass = False
        push_robots = False

    class external_push:
        enabled = True
        force_range_n = [300.0, 700.0]
        duration_range_s = [0.08, 0.15]
        onset_range_s = [0.5, 1.0]
        random_direction = True
        direction_xy = [1.0, 0.0]
        deterministic_reset = True

    class noise(G1RoughCfg.noise):
        add_noise = False

    class rewards(G1RoughCfg.rewards):
        only_positive_rewards = False
        base_height_target = 0.78

        class scales(G1RoughCfg.rewards.scales):
            termination = 0.0
            tracking_lin_vel = 0.0
            tracking_ang_vel = 0.0
            lin_vel_z = 0.0
            ang_vel_xy = 0.0
            orientation = 0.0
            torques = -2.0e-6
            dof_vel = 0.0
            dof_acc = -1.0e-7
            base_height = 0.0
            feet_air_time = 0.0
            collision = 0.0
            feet_stumble = 0.0
            action_rate = -0.002
            stand_still = 0.0
            recovery_upright = 2.0
            recovery_height = 0.8
            unrecovered = -2.0
            head_impact = -12.0
            torso_impact = -4.0
            hand_impact = -1.0


class G1SafeFallCfgPPO(G1RoughCfgPPO):
    class policy(G1RoughCfgPPO.policy):
        actor_hidden_dims = [256, 256, 128]
        critic_hidden_dims = [256, 256, 128]

    class runner(G1RoughCfgPPO.runner):
        policy_class_name = "ActorCritic"
        num_steps_per_env = 40
        experiment_name = "g1_safefall"
        max_iterations = 20000
