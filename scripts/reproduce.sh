#!/usr/bin/env bash
# Full pipeline: train all 135 networks, distil the rules, run both studies, export, test.
# Optional: with FRED_API_KEY set, also runs the real S&P 500 test (data fetched in memory, never stored).
# Training is the slow part (single-threaded jobs, N in parallel; a few hours on a laptop).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
N=${N:-8}
scripts/train_queue.sh scripts/jobs_all.txt "$N"
"$PY" -m dhlab.distill                          # results/distilled.json
"$PY" -m dhlab.study --paths 100000 --boot 2000  # results/results.json
"$PY" -m dhlab.extensions --paths 100000 --boot 2000  # results/extensions.json
"$PY" -m dhlab.symbolic                        # results/symbolic.json (symbolic regression, gplearn)
"$PY" -m dhlab.advanced --paths 100000 --boot 2000  # results/advanced.json
if [ -n "${FRED_API_KEY:-}" ]; then "$PY" -m dhlab.realdata; fi  # results/realdata.json (aggregates only)
"$PY" -m dhlab.export
"$PY" scripts/results_table.py > results/results.md
"$PY" -m pytest -q
