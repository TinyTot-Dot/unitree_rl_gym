#!/bin/bash
#SBATCH --job-name=g1-loco-gif
#SBATCH --partition=gpu_debug
#SBATCH --gres=gpu:a30:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=g1-locomotion-gif-%j.out

set -e

POLICY_RUN="${POLICY_RUN:-Nov26_15-24-13_nominal29_full}"
EVAL_SEED="${EVAL_SEED:-600}"
CHECKPOINTS="${CHECKPOINTS:-50,1000,5000,15000,25000}"

module load GCCcore/10.2.0 Python/3.8.6 libffi/3.3
source "$SCRATCH/unitree/venv/bin/activate"
cd "$SCRATCH/unitree/unitree_rl_gym"
export MUJOCO_GL=egl

IFS=',' read -r -a CHECKPOINT_LIST <<< "$CHECKPOINTS"
if [ "${#CHECKPOINT_LIST[@]}" -eq 0 ]; then
  echo "CHECKPOINTS must contain comma-separated checkpoint numbers." >&2
  exit 2
fi

failures=0
for POLICY_CHECKPOINT in "${CHECKPOINT_LIST[@]}"; do
  if ! [[ "$POLICY_CHECKPOINT" =~ ^[0-9]+$ ]]; then
    echo "Invalid checkpoint number: $POLICY_CHECKPOINT" >&2
    exit 2
  fi

  OUTPUT_DIR="logs/g1_nominal29/locomotion_sweep/${POLICY_RUN}_checkpoint${POLICY_CHECKPOINT}_seed${EVAL_SEED}_job${SLURM_JOB_ID}"
  if ! python legged_gym/scripts/collect_g1_trip_data.py \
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
    --output-dir="$OUTPUT_DIR"; then
    echo "Collection failed at checkpoint $POLICY_CHECKPOINT; continuing." >&2
    failures=$((failures + 1))
    continue
  fi

  TRAJECTORY="$OUTPUT_DIR/trip_episode_0001.npz"
  if [ ! -s "$TRAJECTORY" ]; then
    echo "Trajectory missing or empty: $TRAJECTORY" >&2
    failures=$((failures + 1))
    continue
  fi

  if ! python legged_gym/scripts/render_g1_trajectory_screenshots.py \
    --trajectory="$TRAJECTORY" \
    --backend=egl \
    --gif \
    --fps=15 \
    --width=640 \
    --height=480; then
    echo "Rendering failed at checkpoint $POLICY_CHECKPOINT; continuing." >&2
    failures=$((failures + 1))
    continue
  fi

  echo "Checkpoint $POLICY_CHECKPOINT trajectory and GIF saved in $OUTPUT_DIR"
  echo "Review episodes.csv for outcome and duration before using this as a walking clip."
done

if [ "$failures" -gt 0 ]; then
  echo "$failures checkpoint(s) failed collection or rendering." >&2
  exit 1
fi