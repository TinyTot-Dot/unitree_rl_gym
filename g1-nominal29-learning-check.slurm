#!/bin/bash
#SBATCH --job-name=g1-nominal29-check
#SBATCH --partition=gpu_debug
#SBATCH --gres=gpu:a30:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=g1-nominal29-check-%j.out

set -e

module load GCCcore/10.2.0 Python/3.8.6
source "$SCRATCH/unitree/venv/bin/activate"
cd "$SCRATCH/unitree/unitree_rl_gym"

python legged_gym/scripts/train.py --help >/dev/null

python legged_gym/scripts/smoke_g1_nominal29.py \
  --task=g1_nominal29 \
  --headless \
  --num_envs=1 \
  --seed=1

python legged_gym/scripts/train.py \
  --task=g1_nominal29 \
  --headless \
  --num_envs=64 \
  --max_iterations=500 \
  --seed=1 \
  --run_name=learning_check
