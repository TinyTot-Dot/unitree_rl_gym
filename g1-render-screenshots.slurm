#!/bin/bash
#SBATCH --job-name=g1-render-png
#SBATCH --partition=gpu_debug
#SBATCH --gres=gpu:a30:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=g1-render-screenshots-%j.out

set -e

if [ -z "${TRAJECTORY:-}" ]; then
  echo "Set TRAJECTORY to a collected trip_episode_*.npz file." >&2
  exit 2
fi

module load GCCcore/10.2.0 Python/3.8.6 libffi/3.3
source "$SCRATCH/unitree/venv/bin/activate"
cd "$SCRATCH/unitree/unitree_rl_gym"

export MUJOCO_GL=egl
python legged_gym/scripts/render_g1_trajectory_screenshots.py \
  --trajectory="$TRAJECTORY" \
  --backend=egl \
  --gif \
  --fps=15 \
  --width=640 \
  --height=480
