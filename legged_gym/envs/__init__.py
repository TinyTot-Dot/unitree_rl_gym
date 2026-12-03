from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR

from legged_gym.envs.go2.go2_config import GO2RoughCfg, GO2RoughCfgPPO
from legged_gym.envs.h1.h1_config import H1RoughCfg, H1RoughCfgPPO
from legged_gym.envs.h1.h1_env import H1Robot
from legged_gym.envs.h1_2.h1_2_config import H1_2RoughCfg, H1_2RoughCfgPPO
from legged_gym.envs.h1_2.h1_2_env import H1_2Robot
from legged_gym.envs.g1.g1_config import G1RoughCfg, G1RoughCfgPPO
from legged_gym.envs.g1.g1_env import G1Robot
from legged_gym.envs.g1.g1_fault_config import G1FaultCfg, G1FaultCfgPPO
from legged_gym.envs.g1.g1_fault_env import G1FaultRobot
from legged_gym.envs.g1.g1_safefall_config import G1SafeFallCfg, G1SafeFallCfgPPO
from legged_gym.envs.g1.g1_safefall_env import G1SafeFallRobot
from legged_gym.envs.g1.g1_safefall_trip_config import (
    G1SafeFallTripCfg,
    G1SafeFallTripCfgPPO,
)
from legged_gym.envs.g1.g1_nominal29_config import G1Nominal29Cfg, G1Nominal29CfgPPO
from legged_gym.envs.g1.g1_trip_config import G1TripCfg, G1TripCfgPPO
from legged_gym.envs.g1.g1_trip_env import G1SafeFallTripRobot, G1TripRobot
from .base.legged_robot import LeggedRobot

from legged_gym.utils.task_registry import task_registry

task_registry.register( "go2", LeggedRobot, GO2RoughCfg(), GO2RoughCfgPPO())
task_registry.register( "h1", H1Robot, H1RoughCfg(), H1RoughCfgPPO())
task_registry.register( "h1_2", H1_2Robot, H1_2RoughCfg(), H1_2RoughCfgPPO())
task_registry.register( "g1", G1Robot, G1RoughCfg(), G1RoughCfgPPO())
task_registry.register( "g1_fault", G1FaultRobot, G1FaultCfg(), G1FaultCfgPPO())
task_registry.register( "g1_safefall", G1SafeFallRobot, G1SafeFallCfg(), G1SafeFallCfgPPO())
task_registry.register( "g1_safefall_trip", G1SafeFallTripRobot, G1SafeFallTripCfg(), G1SafeFallTripCfgPPO())
task_registry.register( "g1_nominal29", G1Robot, G1Nominal29Cfg(), G1Nominal29CfgPPO())
task_registry.register( "g1_trip", G1TripRobot, G1TripCfg(), G1TripCfgPPO())
