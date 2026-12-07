#!/usr/bin/env bash
# Teacher recurrences (Figure 3 and the appendix teacher figures and tables), exact population loss, CPU only.
# 3 mode types x 7 timescales x 6 methods x 5 step sizes = 630 runs of 2000 steps, one core each.
#   JOBS=16 bash scripts/run_teacher.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
JOBS=${JOBS:-8}
OUT=runs/teacher
mkdir -p "$OUT"
for kind in normal rotation nonnormal; do
  for tau in 10 30 100 300 1000 3000 10000; do
    for method in proj sn chart ours ours_noT ours_elem; do
      for lr in 1e-3 3e-3 1e-2 3e-2 1e-1; do
        out="$OUT/${kind}_${tau}_${method}_${lr}.json"
        if [ -f "$out" ]; then continue; fi
        printf '%s\0' "OMP_NUM_THREADS=1 PYTHONPATH=src $PYTHON experiments/run_teacher.py --kind $kind --tau $tau --method $method --lr $lr --out $out"
      done
    done
  done
done | xargs -0 -n 1 -P "$JOBS" sh -c 'eval "$1"' sh
