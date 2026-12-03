import numpy as np

if not hasattr(np, "float"):
    np.float = float

import isaacgym
import torch

from legged_gym.envs import task_registry
from legged_gym.utils import get_args


def main():
    args = get_args()
    env, _ = task_registry.make_env(name="g1_nominal29", args=args)
    if env.num_dofs != 29 or env.num_actions != 29:
        raise RuntimeError(
            "Expected 29 DOFs/actions, got {}/{}".format(
                env.num_dofs, env.num_actions
            )
        )

    actions = torch.zeros(
        env.num_envs,
        env.num_actions,
        dtype=torch.float,
        device=env.device,
    )
    observations = env.get_observations()
    privileged_observations = env.get_privileged_observations()
    for step in range(3):
        observations, privileged_observations, _, dones, _ = env.step(actions)
        if torch.any(dones):
            raise RuntimeError(
                "Nominal29 environment terminated during zero-action smoke step {}".format(
                    step + 1
                )
            )

    if tuple(observations.shape) != (env.num_envs, 98):
        raise RuntimeError("Unexpected actor observation shape: {}".format(observations.shape))
    if tuple(privileged_observations.shape) != (env.num_envs, 101):
        raise RuntimeError(
            "Unexpected critic observation shape: {}".format(privileged_observations.shape)
        )
    if not torch.isfinite(observations).all():
        raise RuntimeError("Actor observations contain non-finite values")
    if not torch.isfinite(privileged_observations).all():
        raise RuntimeError("Critic observations contain non-finite values")

    print(
        "G1 nominal29 smoke test passed: dofs={}, actions={}, actor_obs={}, critic_obs={}".format(
            env.num_dofs,
            env.num_actions,
            tuple(observations.shape),
            tuple(privileged_observations.shape),
        )
    )


if __name__ == "__main__":
    main()
