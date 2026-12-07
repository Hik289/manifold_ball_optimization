#!/usr/bin/env bash
# Pilot (not in the paper's tables): implicit graph layers X = relu(W X A + Omega U) with ||W||_2 < kappa on
# Cora and CiteSeer (0.5% labels) and on synthetic chains of length 100; needs torch_geometric.
#   GPUS=0 bash scripts/pilots/implicit_graph.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-python}
OUT=runs/pilots/implicit_graph
mkdir -p "$OUT"
JOBFILE="$OUT/jobs.txt"
: > "$JOBFILE"
for m in ignn proj sn chart ours_noT ours; do
  for d in cora citeseer; do
    out="$OUT/${d}_0.005_${m}.json"
    echo "$out PYTHONPATH=src $PYTHON experiments/pilots/run_ignn.py --data $d --label_rate 0.005 --kappa 0.99 --method $m --lr 5e-3 --epochs 500 --threads 1 --out $out" >> "$JOBFILE"
  done
  out="$OUT/chains100_${m}.json"
  echo "$out PYTHONPATH=src $PYTHON experiments/pilots/run_ignn.py --data chains_100 --kappa 0.99 --method $m --lr 5e-3 --epochs 500 --threads 1 --out $out" >> "$JOBFILE"
done
GPUS=${GPUS:-0} $PYTHON experiments/jobqueue.py "$JOBFILE" "${JOBS_PER_GPU:-2}"
