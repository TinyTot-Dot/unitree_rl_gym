# G1 29-DoF Nominal and SafeFall Experiment

This guide documents the G1 research additions in this fork of
[Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym).
The nominal and SafeFall-inspired G1 policies use PPO through the repository's
`rsl_rl` runner. The SafeFall environment, rewards, disturbance protocol, and
evaluation are an experimental adaptation; they are **not claimed to be an exact
reproduction** of a paper.

## What is included

- Separate 29-DoF nominal, SafeFall, and obstacle-trip task configurations.
- Configurable horizontal pelvis pushes for evaluation.
- Push/fall collection with per-link rigid-contact-pair measurements filtered
  for the ground body.
- Trip collection and obstacle-contact detection.
- Offline PNG/GIF rendering of collected 29-DoF poses with MuJoCo. For trip
  trajectories, the renderer draws the obstacle using its recorded dimensions.
- Slurm launchers for ACES/HPRC GPU nodes.

Useful entry points:

| Purpose | File |
|---|---|
| Nominal task | `legged_gym/envs/g1/g1_nominal29_config.py` |
| SafeFall task and reward | `legged_gym/envs/g1/g1_safefall_config.py`, `legged_gym/envs/g1/g1_safefall_env.py` |
| Trip environments | `legged_gym/envs/g1/g1_trip_config.py`, `legged_gym/envs/g1/g1_safefall_trip_config.py`, `legged_gym/envs/g1/g1_trip_env.py` |
| Push data and ground contact metrics | `legged_gym/scripts/collect_g1_fall_data.py`, `legged_gym/scripts/g1_contact_metrics.py` |
| Trip trajectory/data collection | `legged_gym/scripts/collect_g1_trip_data.py` |
| Pose screenshot/GIF rendering | `legged_gym/scripts/render_g1_trajectory_screenshots.py` |
| Example Slurm jobs | `g1-fall-data.slurm`, `g1-trip-data.slurm`, `g1-render-screenshots.slurm`, `g1-locomotion-data.slurm` |

The runnable deliverable is source code (Python entry points and Slurm
launchers); this project does not build a standalone compiled executable.

## Requirements and execution environment

The simulation collectors require Linux, NVIDIA drivers/CUDA, Isaac Gym, PyTorch,
and the project's `rsl_rl` dependencies. The ACES scripts in this repository
were written for the following module and virtual-environment setup:

```bash
module load GCCcore/10.2.0 Python/3.8.6
source "$SCRATCH/unitree/venv/bin/activate"
cd "$SCRATCH/unitree/unitree_rl_gym"
```

The offline MuJoCo renderer also needs MuJoCo, Pillow, an EGL-capable graphics
device, and ACES `libffi`:

```bash
module load GCCcore/10.2.0 Python/3.8.6 libffi/3.3
source "$SCRATCH/unitree/venv/bin/activate"
cd "$SCRATCH/unitree/unitree_rl_gym"
```

Install and configure Isaac Gym and the base repository dependencies using the
upstream [setup guide](doc/setup_en.md). This is not a self-contained pip-only
project: Isaac Gym must be installed separately, and the Slurm launchers assume
an ACES allocation. The launchers intentionally contain no personal or
project-specific Slurm account ID. If your cluster requires an account, pass
it when submitting a job instead of adding it to a committed script:

```bash
sbatch --account=YOUR_ALLOCATION --export=ALL,... your-job.slurm
```

Replace `YOUR_ALLOCATION` locally. Do not commit a private allocation ID.

**Run simulation commands on an allocated GPU compute node**, normally by
submitting a Slurm job. Login nodes may not have `libcuda.so.1`; running Isaac
Gym directly there fails even with `--pipeline=cpu`.

## Policy checkpoints

Trained checkpoints are not included in Git. Place the appropriate
`model_<iteration>.pt` file in the corresponding experiment run directory:

```text
logs/g1_nominal29/<nominal-run>/model_<checkpoint>.pt
logs/g1_safefall/<safefall-run>/model_<checkpoint>.pt
```

The example runs used during development were:

```text
Nominal:  Nov26_15-24-13_nominal29_full / model_500.pt
SafeFall: Nov28_03-49-57_safefall_recovery_v1 / model_17450.pt
```

These are local run identifiers, not downloadable checkpoint assets. Obtain
the checkpoint files separately before running an evaluation. Do not commit
large checkpoints or generated trajectory data to the source repository;
use Git LFS or a release/data archive if the final report requires the weights.

## Training

The repository's general training entry point is:

```bash
python legged_gym/scripts/train.py --task=g1_nominal29 --headless \
  --num_envs=512 --max_iterations=25000 --seed=1 --run_name=nominal29_full
```

SafeFall training uses its registered trip task and a separate experiment:

```bash
python legged_gym/scripts/train.py --task=g1_safefall_trip --headless \
  --num_envs=512 --max_iterations=20000 --seed=1 \
  --run_name=safefall_recovery_v1
```

Run these commands only inside a suitable Slurm allocation. The repository
also contains example site-specific launchers `g1-nominal29-train.slurm` and
`g1-safefall-train.slurm`; inspect their account, partition, and preflight-log
settings before using them on another cluster.

## Push and ground-impact data

Submit a short matched 900 N comparison (five episodes per condition; this is
one no-push condition plus four push directions):

```bash
sbatch --export=ALL,POLICY_TASK=g1_nominal29,\
POLICY_RUN=Nov26_15-24-13_nominal29_full,POLICY_CHECKPOINT=500,\
PUSH_FORCES_N=900,EPISODES_PER_CONDITION=5,EVAL_SEED=800 g1-fall-data.slurm
```

```bash
sbatch --export=ALL,POLICY_TASK=g1_safefall,\
POLICY_RUN=Nov28_03-49-57_safefall_recovery_v1,POLICY_CHECKPOINT=17450,\
PUSH_FORCES_N=900,EPISODES_PER_CONDITION=5,EVAL_SEED=800 g1-fall-data.slurm
```

The launcher uses `--pipeline=cpu` for Isaac Gym rigid contact-pair access.
The collector identifies contacts involving the ground body, then records
per-link ground normal-force peaks and sampled impulses. The `ground_*` CSV
columns are the ground-contact metrics; `peak_contact_force_by_body_n` is the
separate, non-ground-specific net-contact tensor metric. Interpret all values
as simulator outputs, not physical measurements.

Each run writes `episodes.csv` and compressed per-episode `.npz` trajectories
under `logs/<experiment>/push_data/`. These generated files are intentionally
not part of the source-code commit.

## Obstacle-trip and nominal locomotion trajectories

For a one-episode nominal no-obstacle trajectory, the provided launcher sets
the obstacle height to zero:

```bash
sbatch --export=ALL,POLICY_RUN=Nov26_15-24-13_nominal29_full,\
POLICY_CHECKPOINT=500,EVAL_SEED=600 g1-locomotion-data.slurm
```

For SafeFall with a 0.30 m obstacle, select array index 3:

```bash
sbatch --array=3 --export=ALL,POLICY_TASK=g1_safefall,\
POLICY_RUN=Nov28_03-49-57_safefall_recovery_v1,POLICY_CHECKPOINT=17450 \
g1-trip-data.slurm
```

Trip data is stored under `logs/<experiment>/trip_data/`; nominal
obstacle-free locomotion data is stored under `logs/g1_nominal29/locomotion_data/`.
The trip collector's rigid contact-pair metadata warns that static mesh
obstacle contacts may share the ground-body identifier. **Do not describe
trip-run ground-contact fields as floor-only impact measurements.**

## Render PNG screenshots and GIFs

Rendering uses the saved trajectory poses and the 29-DoF MuJoCo model. It does
not require the Isaac Gym viewer and avoids the VNC viewer path that was
observed to segfault on the development cluster.

After a data job completes, locate a trajectory:

```bash
find logs/g1_nominal29/locomotion_data logs/g1_safefall/trip_data \
  -type f -name 'trip_episode_0001.npz' -print
```

Submit the renderer on a GPU node, replacing the example path:

```bash
sbatch --export=ALL,TRAJECTORY=logs/g1_safefall/trip_data/<run-folder>/trip_episode_0001.npz \
  g1-render-screenshots.slurm
```

The job writes PNG frames and an animated GIF under a `screenshots/`
subdirectory beside the trajectory. The renderer uses
`resources/robots/g1_description/g1_29dof.xml`, maps joints by name, and adds
the recorded trip obstacle to the rendered scene. This is a **rendered
pose-animation**, not an Isaac Gym screen recording or a MuJoCo physics replay;
the model's motion between recorded poses is not simulated.

## Output interpretation and validation limits

- A configured maximum duration is only an upper bound. Collection stops early
  if the simulated robot meets the environment's termination criteria.
- In the development run, nominal checkpoint 500 terminated after 12 control
  steps (about 0.26 s) due to excessive roll. It did **not** produce a
  sustained walking demo. Screen checkpoints with
  `g1-nominal29-evaluate.slurm` before presenting a clip as walking.
- The recorded SafeFall checkpoint 17450 push smoke set contained one
  no-push episode and one episode per 900 N direction; all five were classified
  as falls. This sample is too small to support robust policy-comparison or
  tail-risk claims.
- The ground-contact-pair implementation has been exercised on an ACES run,
  but reported contact forces remain Isaac Gym simulation values and depend on
  the collision geometry and solver. State the method and sample size in any
  report.
- Trip-obstacle tests and floor-only push/fall tests answer different contact
  questions; keep their results separate.

## Report and reproducibility checklist

For a report repository, include the source changes, these runnable Python and
Slurm entry points, and this README. Do not label a short-fall clip as
locomotion. Record the policy run/checkpoint, seed, force or obstacle settings,
episode count, and output CSV/trajectory path alongside any reported result.
The original repository's license remains applicable; retain its notices and
review `LICENSE` before redistributing the fork.
