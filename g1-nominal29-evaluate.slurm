#!/bin/bash
#SBATCH --job-name=g1-nominal29-eval
#SBATCH --partition=gpu_debug
#SBATCH --gres=gpu:a30:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=g1-nominal29-eval-%j.out

set -e

module load GCCcore/10.2.0 Python/3.8.6
source "$SCRATCH/unitree/venv/bin/activate"
cd "$SCRATCH/unitree/unitree_rl_gym"

CHECKPOINTS="${CHECKPOINTS:-50,250,500,1000,2500,5000,10000,15000,20000,25000}"
EVAL_EPISODES="${EVAL_EPISODES:-10}"
EVAL_SEED="${EVAL_SEED:-1}"
COMMAND_X="${COMMAND_X:-0.5}"

python legged_gym/scripts/evaluate_g1_nominal29.py \
  --task=g1_nominal29 \
  --headless \
  --num_envs=1 \
  --seed="$EVAL_SEED" \
  --load_run=Nov26_15-24-13_nominal29_full \
  --checkpoints="$CHECKPOINTS" \
  --episodes="$EVAL_EPISODES" \
  --command-x="$COMMAND_X"
