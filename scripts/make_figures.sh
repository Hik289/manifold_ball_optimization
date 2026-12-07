#!/usr/bin/env bash
# All figures and tables of the paper from the raw results (figures/out, figures/out/tables).
#   bash scripts/make_figures.sh                     # the results of the paper (results/)
#   MBOPT_RESULTS=runs bash scripts/make_figures.sh  # your own runs
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
for f in fig_theory fig_teacher fig_mechanism fig_curves fig_sequence fig_teacher_ablation fig_lr fig_separation; do
  $PYTHON figures/$f.py > /dev/null
done
$PYTHON figures/make_results_tex.py
$PYTHON figures/make_appendix_tables.py
$PYTHON figures/claims_check.py
$PYTHON figures/ucr_extra_summary.py
echo "figures and tables written to figures/out"
