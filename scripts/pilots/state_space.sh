#!/usr/bin/env bash
# Pilot (not in the paper's tables): dense linear state-space encoders.
#   (1) teacher-student system identification with long memories (CPU, 32 states, 300 epochs)
#   (2) ETTh1 / ETTh2 forecasting, lookback 96 -> horizon 96 (GPU, 64 states); expects data/ett/ETTh1.csv, ETTh2.csv
#   GPUS=0 bash scripts/pilots/state_space.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-python}
OUT=runs/pilots/state_space
mkdir -p "$OUT"
for task in sysid_normal sysid_nonnormal; do
  for m in adam proj sn chart ours_noT ours; do
    for lr in 1e-3 1e-2; do
      out="$OUT/${task}_${m}_${lr}.json"
      if [ -f "$out" ] && grep -q '"done": true' "$out"; then continue; fi   # finished runs only
      printf '%s\0' "OMP_NUM_THREADS=1 PYTHONPATH=src $PYTHON experiments/pilots/run_seq.py --task $task --method $m --lr $lr --epochs 300 --hidden 32 --device cpu --eval_every 10 --out $out > ${out%.json}.log 2>&1"
    done
  done
done | xargs -0 -n 1 -P "${JOBS:-8}" sh -c 'eval "$1"' sh
JOBFILE="$OUT/jobs_ett.txt"
: > "$JOBFILE"
for d in ETTh1 ETTh2; do
  for m in proj sn chart ours_noT ours; do
    out="$OUT/${d}_${m}.json"
    echo "$out PYTHONPATH=src $PYTHON experiments/pilots/run_seq.py --task ett_$d --method $m --lr 1e-3 --epochs 300 --lookback 96 --horizon 96 --hidden 64 --eval_every 5 --out $out" >> "$JOBFILE"
  done
done
GPUS=${GPUS:-0} $PYTHON experiments/jobqueue.py "$JOBFILE" "${JOBS_PER_GPU:-2}"
