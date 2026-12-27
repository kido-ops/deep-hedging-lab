#!/usr/bin/env bash
# Original pipeline only: 246 checkpoints (135 + 63 + 15 + 12 + 9 + 12).
# For the separate CVaR and B3 pipeline see scripts/run_followup.sh and FOLLOWUP.md.
# The real-data test downloads the French daily market factor into memory; nothing of it is stored.
# Training is the slow part (single-threaded jobs, N in parallel; a few hours on a laptop).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
N=${N:-8}
scripts/train_queue.sh scripts/jobs_all.txt "$N"
scripts/run_jobs_steps.sh scripts/jobs_iter7.txt "$N"   # training budgets, path-dependent claims, Heston net seeing v
"$PY" -m dhlab.distill                          # results/distilled.json
"$PY" -m dhlab.study --paths 100000 --boot 2000  # results/results.json
"$PY" -m dhlab.extensions --paths 100000 --boot 2000  # results/extensions.json
"$PY" -m dhlab.symbolic                        # results/symbolic.json (symbolic regression, gplearn)
"$PY" scripts/solve_heston.py 4                # results/heston_optimum.npz (exact Heston optimum, ~10 min per cost)
"$PY" -m dhlab.advanced --paths 100000 --boot 2000  # results/advanced.json
"$PY" -m dhlab.realdata                        # results/realdata.json (US market since 1926, aggregates only)
scripts/run_walkforward.sh                      # 15 networks for real markets, results/walkforward.json (US and dollar/real, aggregates only)
scripts/run_diagnostics.sh                      # 12 networks, results/diagnostics.json (why no reliable edge on real markets)
scripts/run_quotes.sh                           # 9 networks, results/quotes.json (bid and ask)
scripts/run_limits.sh                           # 12 networks, results/limits.json (held to 0-1 share, twelve fresh currencies)
"$PY" -m dhlab.export
"$PY" scripts/results_table.py > results/results.md
"$PY" -m pytest -q
