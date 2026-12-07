#!/usr/bin/env bash
# Pilot (not in the paper's tables): output-error identification of DaISy benchmark systems with a stable
# linear state-space model, 16 states, 2000 full-sequence steps, CPU. Expects data/daisy/<name>.dat.
#   JOBS=16 bash scripts/pilots/sysid_daisy.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-python}
JOBS=${JOBS:-8}
OUT=runs/pilots/daisy
mkdir -p "$OUT"
for d in exchanger evaporator steamgen cstr winding glassfurnace CD_player_arm flutter robot_arm dryer \
         ballbeam thermic_res_wall heating_system pHdata; do
  for m in adam proj sn chart ours_noT ours ours_elem; do
    for lr in 1e-3 3e-3 1e-2 3e-2; do
      out="$OUT/${d}_${m}_${lr}.json"
      if [ -f "$out" ]; then continue; fi
      printf '%s\0' "OMP_NUM_THREADS=1 PYTHONPATH=src $PYTHON experiments/pilots/run_daisy.py --data $d --method $m --lr $lr --out $out > ${out%.json}.log 2>&1"
    done
  done
done | xargs -0 -n 1 -P "$JOBS" sh -c 'eval "$1"' sh
