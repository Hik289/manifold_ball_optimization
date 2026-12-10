#!/usr/bin/env bash
# All figures and tables of the paper from the raw results: figures (PDF and PNG) in figures/out, LaTeX tables and
# snippets in figures/out/tables, and the printed output of every script (the numbers quoted in the text and the
# checks of the claims) in figures/out/logs/<script>.txt. The table of numerical checks (checks_rows.tex) comes from
# bash scripts/run_theory.sh, which recomputes it.
#   bash scripts/make_figures.sh                     # the results of the paper (results/)
#   MBOPT_RESULTS=runs bash scripts/make_figures.sh  # your own runs
# Most appendix scripts assert the statements of the paper; with your own runs, a failed script names the statement
# that no longer holds (see its log).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
LOGS=figures/out/logs
mkdir -p "$LOGS"
SCRIPTS=(
  # figures; fig_method is Figure 1
  fig_method fig_theory fig_teacher fig_mechanism fig_curves fig_sequence fig_teacher_ablation fig_lr fig_separation
  fig_app_losses fig_app_memory fig_app_nonnormal fig_app_spectrum fig_app_teacher_traj
  # tables (make_app_robust_table checks its rule against the Table 2 written by make_results_tex)
  make_results_tex make_tables make_appendix_tables make_app_hits_table make_app_lr_counts make_app_pilot_table
  make_app_ucr_table make_app_speed_table make_app_replicates make_app_robust_table make_app_variants_cap
  make_app_pilots_extra ucr_extra_summary
  # the data-dependent sentences of Section 5
  claims_check
)
failed=""
for f in "${SCRIPTS[@]}"; do
  if $PYTHON "figures/$f.py" > "$LOGS/$f.txt" 2>&1; then
    echo "ok      $f"
  else
    echo "FAILED  $f (see $LOGS/$f.txt)"
    failed="$failed $f"
  fi
done
if ! grep -qx 'ALL CLAIMS HOLD' "$LOGS/claims_check.txt"; then
  echo "claims_check: some claims fail (see $LOGS/claims_check.txt)"
  failed="$failed claims_check"
fi
if [ -n "$failed" ]; then
  echo "failed:$failed"
  exit 1
fi
echo "figures in figures/out, tables in figures/out/tables, printed output in $LOGS"
