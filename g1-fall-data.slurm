#!/bin/bash
#SBATCH --job-name=g1-fall-data
#SBATCH --partition=gpu_debug
#SBATCH --gres=gpu:a30:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=g1-fall-data-%j.out

set -e

POLICY_TASK="${POLICY_TASK:-g1_nominal29}"
POLICY_RUN="${POLICY_RUN:-Nov26_15-24-13_nominal29_full}"
POLICY_CHECKPOINT="${POLICY_CHECKPOINT:-${NOMINAL29_CHECKPOINT:-}}"
PUSH_FORCES_N="${PUSH_FORCES_N:-300,600,900}"
EPISODES_PER_CONDITION="${EPISODES_PER_CONDITION:-5}"
EVAL_SEED="${EVAL_SEED:-1}"
if [ -z "$POLICY_CHECKPOINT" ]; then
  echo "Set POLICY_CHECKPOINT (or NOMINAL29_CHECKPOINT for the nominal policy)." >&2
  exit 2
fi

module load GCCcore/10.2.0 Python/3.8.6
source "$SCRATCH/unitree/venv/bin/activate"
cd "$SCRATCH/unitree/unitree_rl_gym"

if [ "$POLICY_TASK" = "g1_safefall" ]; then
  MIN_FALL_RATE="${PROTECTED_MIN_FALL_RATE:-0.0}"
else
  MIN_FALL_RATE="${NOMINAL_MIN_FALL_RATE:-0.8}"
fi

python legged_gym/scripts/collect_g1_fall_data.py \
  --task="$POLICY_TASK" \
  --pipeline=cpu \
  --headless \
  --num_envs=1 \
  --seed="$EVAL_SEED" \
  --run="$POLICY_RUN" \
  --checkpoint="$POLICY_CHECKPOINT" \
  --episodes-per-condition="$EPISODES_PER_CONDITION" \
  --push-forces-n="$PUSH_FORCES_N" \
  --push-duration-seconds=0.15 \
  --trigger-seconds=0.15 \
  --max-duration-seconds=6.0 \
  --command-x=0.5 \
  --failure-force-threshold-n=600 \
  --min-fall-rate="$MIN_FALL_RATE"
