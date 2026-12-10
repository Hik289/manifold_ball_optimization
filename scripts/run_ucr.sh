#!/usr/bin/env bash
# UCR time series (the UWave column of Table 2): one dense linear recurrent layer with 64 states, 2000 epochs per
# run, CPU with two threads per run. Runs every series in SERIES (default: UWaveGestureLibraryAll) and expects
# data/ucr/<Name>/<Name>_TRAIN.txt and <Name>_TEST.txt for each of them.
#   JOBS=12 bash scripts/run_ucr.sh
#   SERIES="UWaveGestureLibraryAll FordA" JOBS=12 bash scripts/run_ucr.sh     # other series of the UCR archive
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
JOBS=${JOBS:-6}
SERIES=${SERIES:-UWaveGestureLibraryAll}
OUT=runs/ucr
mkdir -p "$OUT"
{
  for d in $SERIES; do
    echo "$d ours_noT 1e-2"
    for m in proj sn chart adam; do echo "$d $m 1e-3"; done
    echo "$d chart 1e-2"
    if [ "$d" != HandOutlines ]; then echo "$d chart 3e-3"; fi
    if [ "$d" = UWaveGestureLibraryAll ]; then echo "$d chart_cap 1e-3"; fi   # control: chart with the cap
  done
} | while read -r d m lr; do
  out="$OUT/${d}_${m}_${lr}.json"
  if [ -f "$out" ] && grep -q '"done": true' "$out"; then continue; fi   # finished runs only
  printf '%s\0' "OMP_NUM_THREADS=2 PYTHONPATH=src $PYTHON experiments/run_ucr.py --task $d --method $m --lr $lr --epochs 2000 --eval_every 10 --out $out > ${out%.json}.log 2>&1"
done | xargs -0 -n 1 -P "$JOBS" sh -c 'eval "$1"' sh
