#!/usr/bin/env bash
# Numerical checks without training: simulations of three theorems, numerical checks of the main results, and
# the per-step cost of the update (timings depend on the machine). Writes results/*.json.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
$PYTHON experiments/theory_sims.py
$PYTHON experiments/theory_checks.py
$PYTHON experiments/cost_bench.py
