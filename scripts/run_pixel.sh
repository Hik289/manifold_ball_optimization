#!/usr/bin/env bash
# Pixel-level MNIST, Fashion-MNIST and CIFAR-10 (Table 2): one dense linear recurrent layer with 128 states,
# 2000 epochs per run. GPU jobs through experiments/jobqueue.py (JOBS_PER_GPU concurrent jobs on each GPU).
#   GPUS=0,1 JOBS_PER_GPU=2 bash scripts/run_pixel.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
OUT=runs/seq
mkdir -p "$OUT"
JOBFILE="$OUT/jobs.txt"
: > "$JOBFILE"
job() {  # task method lr
  out="$OUT/$1_$2_$3.json"
  echo "$out PYTHONPATH=src $PYTHON experiments/run_smnist.py --task $1 --method $2 --lr $3 --epochs 2000 --eval_every 10 --out $out" >> "$JOBFILE"
}
for t in smnist psmnist psfmnist scifar; do
  job "$t" ours_noT 1e-2                       # CorrelationAdam
  for m in proj sn chart adam; do job "$t" "$m" 1e-3; done
  job "$t" chart 3e-3; job "$t" chart 1e-2     # the fixed chart at three step sizes
done
job psmnist ours 1e-2                          # ablations: parallel transport, entrywise second moment
job psmnist ours_elem 1e-2
for t in smnist psmnist psfmnist; do job "$t" chart_cap 1e-2; done   # control: chart with the cap of CorrelationAdam
GPUS=${GPUS:-0} $PYTHON experiments/jobqueue.py "$JOBFILE" "${JOBS_PER_GPU:-2}"
