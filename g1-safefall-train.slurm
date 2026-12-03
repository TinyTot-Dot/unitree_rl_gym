#!/bin/bash
#SBATCH --job-name=g1-safefall-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a30:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=g1-safefall-train-%j.out

set -e

module load GCCcore/10.2.0 Python/3.8.6
source "$SCRATCH/unitree/venv/bin/activate"
cd "$SCRATCH/unitree/unitree_rl_gym"

python legged_gym/scripts/train.py \
  --task=g1_safefall_trip \
  --headless \
  --num_envs=512 \
  --max_iterations=20000 \
  --seed=1 \
  --run_name=safefall_recovery_v1
