#!/usr/bin/env bash
# UCR long time series (Table 2 and the limitations appendix): one dense linear recurrent layer with 64 states,
# 2000 epochs per run, CPU with two threads per run. Expects data/ucr/<Name>/<Name>_TRAIN.txt and _TEST.txt.
#   JOBS=12 bash scripts/run_ucr.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
JOBS=${JOBS:-6}
OUT=runs/ucr
mkdir -p "$OUT"
{
  for d in UWaveGestureLibraryAll FordA StarLightCurves MixedShapesRegularTrain HandOutlines; do
    echo "$d ours_noT 1e-2"
    for m in proj sn chart adam; do echo "$d $m 1e-3"; done
    echo "$d chart 1e-2"
    if [ "$d" != HandOutlines ]; then echo "$d chart 3e-3"; fi
  done
  echo "UWaveGestureLibraryAll chart_cap 1e-3"
} | while read -r d m lr; do
  out="$OUT/${d}_${m}_${lr}.json"
  if [ -f "$out" ] && grep -q '"done": true' "$out"; then continue; fi   # finished runs only
  printf '%s\0' "OMP_NUM_THREADS=2 PYTHONPATH=src $PYTHON experiments/run_ucr.py --task $d --method $m --lr $lr --epochs 2000 --eval_every 10 --out $out > ${out%.json}.log 2>&1"
done | xargs -0 -n 1 -P "$JOBS" sh -c 'eval "$1"' sh
