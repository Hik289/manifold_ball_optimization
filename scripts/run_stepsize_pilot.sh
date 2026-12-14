#!/usr/bin/env bash
# Step-size pilot on permuted MNIST (200-epoch budget; the paper compares the runs after 50 or 100 epochs).
#   GPUS=0 JOBS_PER_GPU=4 bash scripts/run_stepsize_pilot.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
OUT=runs/stepsize_pilot
mkdir -p "$OUT"
JOBFILE="$OUT/jobs.txt"
: > "$JOBFILE"
for ml in "ours_noT 1e-2" "ours_noT 3e-3" "ours 1e-3" "ours 3e-3" "ours_elem 3e-3" "proj 1e-3" "proj 3e-3" \
          "sn 1e-3" "sn 3e-3" "chart 1e-3" "chart 3e-3" "chart 1e-2" "orth 1e-3"; do
  set -- $ml
  out="$OUT/psmnist_$1_$2.json"
  echo "$out PYTHONPATH=src $PYTHON experiments/run_smnist.py --task psmnist --method $1 --lr $2 --epochs 200 --eval_every 5 --out $out" >> "$JOBFILE"
done
GPUS=${GPUS:-0} $PYTHON experiments/jobqueue.py "$JOBFILE" "${JOBS_PER_GPU:-2}"
