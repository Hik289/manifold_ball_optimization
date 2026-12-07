#!/usr/bin/env bash
# Pilot (not in the paper's tables): step-by-step linear recurrent networks on the copy task (T = 100) and the
# adding problem (T = 200), 300 epochs, GPU.
#   GPUS=0 bash scripts/pilots/rnn_long_memory.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-python}
OUT=runs/pilots/rnn
mkdir -p "$OUT"
JOBFILE="$OUT/jobs.txt"
: > "$JOBFILE"
for task in "copy 100" "adding 200"; do
  set -- $task
  for m in adam proj sn chart orth ours_noT ours; do
    out="$OUT/${1}${2}_${m}.json"
    echo "$out PYTHONPATH=src $PYTHON experiments/pilots/run_rnn.py --task $1 --T $2 --cell linear --method $m --lr 1e-3 --epochs 300 --threads 1 --eval_every 10 --out $out" >> "$JOBFILE"
  done
done
GPUS=${GPUS:-0} $PYTHON experiments/jobqueue.py "$JOBFILE" "${JOBS_PER_GPU:-2}"
