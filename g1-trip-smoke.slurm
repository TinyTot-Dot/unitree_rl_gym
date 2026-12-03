#!/bin/bash
#SBATCH --job-name=g1-trip-smoke
#SBATCH --partition=gpu_debug
#SBATCH --gres=gpu:a30:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=g1-trip-smoke-%j.out

set -e

POLICY_TASK="${POLICY_TASK:-g1_nominal29}"
POLICY_RUN="${POLICY_RUN:-Nov26_15-24-13_nominal29_full}"
POLICY_CHECKPOINT="${POLICY_CHECKPOINT:-${NOMINAL29_CHECKPOINT:-}}"
if [ "$POLICY_TASK" = "g1_nominal29" ]; then
  TRIP_TASK="g1_trip"
elif [ "$POLICY_TASK" = "g1_safefall" ]; then
  TRIP_TASK="g1_safefall_trip"
else
  echo "POLICY_TASK must be g1_nominal29 or g1_safefall." >&2
  exit 2
fi
if [ -z "$POLICY_CHECKPOINT" ]; then
  echo "Set POLICY_CHECKPOINT (or NOMINAL29_CHECKPOINT for nominal)." >&2
  exit 2
fi

module load GCCcore/10.2.0 Python/3.8.6
source "$SCRATCH/unitree/venv/bin/activate"
cd "$SCRATCH/unitree/unitree_rl_gym"

python legged_gym/scripts/collect_g1_trip_data.py \
  --task="$TRIP_TASK" \
  --pipeline=cpu \
  --headless \
  --num_envs=1 \
  --run="$POLICY_RUN" \
  --checkpoint="$POLICY_CHECKPOINT" \
  --obstacle-height=0.30 \
  --obstacle-x=-0.25 \
  --episodes=1 \
  --command-x=0.5 \
  --max-duration-seconds=6.0 \
  --seed=100 \
  --require-trip-contact \
  --min-fall-rate=1.0
