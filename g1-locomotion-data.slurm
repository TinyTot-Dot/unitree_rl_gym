#!/bin/bash
#SBATCH --job-name=g1-locomotion-data
#SBATCH --partition=gpu_debug
#SBATCH --gres=gpu:a30:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=g1-locomotion-data-%j.out

set -e

POLICY_RUN="${POLICY_RUN:-Nov26_15-24-13_nominal29_full}"
POLICY_CHECKPOINT="${POLICY_CHECKPOINT:-500}"
EVAL_SEED="${EVAL_SEED:-600}"

module load GCCcore/10.2.0 Python/3.8.6
source "$SCRATCH/unitree/venv/bin/activate"
cd "$SCRATCH/unitree/unitree_rl_gym"

OUTPUT_DIR="logs/g1_nominal29/locomotion_data/${POLICY_RUN}_checkpoint${POLICY_CHECKPOINT}_seed${EVAL_SEED}_$(date +%Y%m%d_%H%M%S)"

python legged_gym/scripts/collect_g1_trip_data.py \
  --task=g1_trip \
  --pipeline=cpu \
  --headless \
  --skip-ground-contact-pairs \
  --num_envs=1 \
  --run="$POLICY_RUN" \
  --checkpoint="$POLICY_CHECKPOINT" \
  --seed="$EVAL_SEED" \
  --obstacle-height=0.0 \
  --obstacle-x=-0.25 \
  --episodes=1 \
  --command-x=0.5 \
  --max-duration-seconds=6.0 \
  --output-dir="$OUTPUT_DIR"
