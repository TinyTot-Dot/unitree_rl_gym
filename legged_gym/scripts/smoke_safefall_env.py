import numpy as np
if not hasattr(np, "float"):
    np.float = float

import isaacgym
import torch

from legged_gym.envs import task_registry
from legged_gym.utils import get_args


def main():
    args = get_args()
    if args.task not in ("g1_safefall", "g1_safefall_trip"):
        raise ValueError("Use --task=g1_safefall or --task=g1_safefall_trip")
    env, _ = task_registry.make_env(name=args.task, args=args)
    if env.num_dofs != 29:
        raise RuntimeError("Expected 29 DOFs, got {}".format(env.num_dofs))
    if env.num_actions != 29:
        raise RuntimeError("Expected 29 actions, got {}".format(env.num_actions))

    expected_bodies = (
        "head_link",
        "torso_link",
        "left_elbow_link",
        "right_elbow_link",
        "left_rubber_hand",
        "right_rubber_hand",
    )
    for body_name in expected_bodies:
        body_index = env.gym.find_actor_rigid_body_handle(
            env.envs[0], env.actor_handles[0], body_name
        )
        if body_index < 0:
            raise RuntimeError("Required rigid body not found: {}".format(body_name))

    actions = torch.zeros(
        env.num_envs,
        env.num_actions,
        dtype=torch.float,
        device=env.device,
    )
    observations = env.get_observations()
    privileged_observations = env.get_privileged_observations()
    for _ in range(3):
        observations, privileged_observations, _, _, _ = env.step(actions)

    if tuple(observations.shape) != (env.num_envs, 475):
        raise RuntimeError("Unexpected actor observation shape: {}".format(observations.shape))
    if tuple(privileged_observations.shape) != (env.num_envs, 505):
        raise RuntimeError(
            "Unexpected critic observation shape: {}".format(privileged_observations.shape)
        )
    if not torch.isfinite(observations).all():
        raise RuntimeError("Actor observations contain non-finite values")
    if not torch.isfinite(privileged_observations).all():
        raise RuntimeError("Critic observations contain non-finite values")

    print(
        "SafeFall smoke test passed: dofs={}, actions={}, actor_obs={}, critic_obs={}".format(
            env.num_dofs,
            env.num_actions,
            tuple(observations.shape),
            tuple(privileged_observations.shape),
        )
    )


if __name__ == "__main__":
    main()
