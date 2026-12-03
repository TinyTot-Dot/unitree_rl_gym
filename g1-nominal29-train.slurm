#!/bin/bash
#SBATCH --job-name=g1-nominal29-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a30:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=g1-nominal29-train-%j.out

set -e

module load GCCcore/10.2.0 Python/3.8.6
source "$SCRATCH/unitree/venv/bin/activate"
cd "$SCRATCH/unitree/unitree_rl_gym"

python - <<'PY'
import re
import statistics
import sys

log_path = "g1-nominal29-check-2419627.out"
with open(log_path, "r") as log_file:
    output = log_file.read()

if "G1 nominal29 smoke test passed:" not in output:
    sys.exit("Nominal29 smoke-test success marker is missing; refusing full training.")
if "Learning iteration 499/500" not in output:
    sys.exit("500-iteration probe did not complete; refusing full training.")

lengths = [
    float(value)
    for value in re.findall(r"Mean episode length:\s*([0-9]+(?:\.[0-9]+)?)", output)
]
if len(lengths) < 20:
    sys.exit(
        "Expected at least 20 episode-length measurements; found {}.".format(
            len(lengths)
        )
    )

recent_median = statistics.median(lengths[-20:])
print(
    "500-iteration probe final 20 episode-length median: {:.2f} steps".format(
        recent_median
    )
)
if recent_median <= 10.0:
    sys.exit(
        "Episode lengths remain too short for full training; "
        "review the probe output before proceeding."
    )
PY

python legged_gym/scripts/train.py --help >/dev/null

python legged_gym/scripts/train.py \
  --task=g1_nominal29 \
  --headless \
  --num_envs=512 \
  --max_iterations=25000 \
  --seed=1 \
  --run_name=nominal29_full
