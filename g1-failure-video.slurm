#!/bin/bash
#SBATCH --job-name=g1-failure-video
#SBATCH --partition=gpu_debug
#SBATCH --gres=gpu:a30:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=g1-failure-video-%j.out

set -e

POLICY_TASK="${POLICY_TASK:-g1_nominal29}"
POLICY_RUN="${POLICY_RUN:-Nov26_15-24-13_nominal29_full}"
POLICY_CHECKPOINT="${POLICY_CHECKPOINT:-${NOMINAL29_CHECKPOINT:-}}"
FAILURE_MODE="${FAILURE_MODE:-trip}"
PUSH_FORCES_N="${PUSH_FORCES_N:-900}"
EVAL_SEED="${EVAL_SEED:-500}"

if [ -z "$POLICY_CHECKPOINT" ]; then
  echo "Set POLICY_CHECKPOINT (or NOMINAL29_CHECKPOINT for nominal)." >&2
  exit 2
fi

module load GCCcore/10.2.0 Python/3.8.6
source "$SCRATCH/unitree/venv/bin/activate"
cd "$SCRATCH/unitree/unitree_rl_gym"

if [ "$FAILURE_MODE" = "push" ]; then
  python legged_gym/scripts/collect_g1_fall_data.py \
    --task="$POLICY_TASK" \
    --pipeline=gpu \
    --headless \
    --skip-ground-contact-pairs \
    --num_envs=1 \
    --seed="$EVAL_SEED" \
    --run="$POLICY_RUN" \
    --checkpoint="$POLICY_CHECKPOINT" \
    --episodes-per-condition=1 \
    --push-forces-n="$PUSH_FORCES_N" \
    --push-duration-seconds=0.15 \
    --trigger-seconds=0.15 \
    --max-duration-seconds=6.0 \
    --command-x=0.5 \
    --failure-force-threshold-n=900 \
    --min-fall-rate=0.0 \
    --record-video
elif [ "$FAILURE_MODE" = "locomotion" ]; then
  if [ "$POLICY_TASK" = "g1_nominal29" ]; then
    TRIP_TASK="g1_trip"
  elif [ "$POLICY_TASK" = "g1_safefall" ]; then
    TRIP_TASK="g1_safefall_trip"
  else
    echo "POLICY_TASK must be g1_nominal29 or g1_safefall." >&2
    exit 2
  fi

  python legged_gym/scripts/collect_g1_trip_data.py \
    --task="$TRIP_TASK" \
    --pipeline=gpu \
    --headless \
    --skip-ground-contact-pairs \
    --num_envs=1 \
    --run="$POLICY_RUN" \
    --checkpoint="$POLICY_CHECKPOINT" \
    --seed="$EVAL_SEED" \
    --obstacle-height=0.0 \
    --episodes=1 \
    --command-x=0.5 \
    --max-duration-seconds=6.0 \
    --record-video
elif [ "$FAILURE_MODE" = "trip" ]; then
  if [ "$POLICY_TASK" = "g1_nominal29" ]; then
    TRIP_TASK="g1_trip"
  elif [ "$POLICY_TASK" = "g1_safefall" ]; then
    TRIP_TASK="g1_safefall_trip"
  else
    echo "POLICY_TASK must be g1_nominal29 or g1_safefall." >&2
    exit 2
  fi

  python legged_gym/scripts/collect_g1_trip_data.py \
    --task="$TRIP_TASK" \
    --pipeline=gpu \
    --headless \
    --skip-ground-contact-pairs \
    --num_envs=1 \
    --run="$POLICY_RUN" \
    --checkpoint="$POLICY_CHECKPOINT" \
    --seed="$EVAL_SEED" \
    --obstacle-height=0.30 \
    --obstacle-x=-0.25 \
    --episodes=1 \
    --command-x=0.5 \
    --max-duration-seconds=6.0 \
    --require-trip-contact \
    --min-fall-rate=0.0 \
    --record-video
else
  echo "FAILURE_MODE must be locomotion, push, or trip." >&2
  exit 2
fi
