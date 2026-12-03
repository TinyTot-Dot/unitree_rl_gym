#!/bin/bash
#SBATCH --job-name=g1-trip-data
#SBATCH --partition=gpu_debug
#SBATCH --gres=gpu:a30:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-3
#SBATCH --output=g1-trip-data-%A_%a.out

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

case "$SLURM_ARRAY_TASK_ID" in
  0) OBSTACLE_HEIGHT=0.00 ;;
  1) OBSTACLE_HEIGHT=0.10 ;;
  2) OBSTACLE_HEIGHT=0.20 ;;
  3) OBSTACLE_HEIGHT=0.30 ;;
  *) echo "Unexpected array index: $SLURM_ARRAY_TASK_ID" >&2; exit 2 ;;
esac

if [ "$POLICY_TASK" = "g1_safefall" ]; then
  MIN_FALL_RATE="${PROTECTED_MIN_FALL_RATE:-0.0}"
elif [ "$OBSTACLE_HEIGHT" != "0.00" ]; then
  MIN_FALL_RATE="${NOMINAL_MIN_FALL_RATE:-0.8}"
else
  MIN_FALL_RATE="${NOMINAL_MIN_FALL_RATE:-0.0}"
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
  --obstacle-height="$OBSTACLE_HEIGHT" \
  --obstacle-x=-0.25 \
  --episodes=10 \
  --command-x=0.5 \
  --max-duration-seconds=6.0 \
  --seed="$((1000 + SLURM_ARRAY_TASK_ID * 100))" \
  --min-fall-rate="$MIN_FALL_RATE"
