#!/usr/bin/env bash
# Full pipeline: train 11 networks, run the study, export to the site, test.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
for m in gbm merton heston; do
  "$PY" -m dhlab.train --models "$m" --seeds 0 1 2 --steps 2000 &
done
"$PY" -m dhlab.train --models mixture --seeds 0 1 --steps 2000 &
wait
"$PY" -m dhlab.study --paths 100000 --boot 1000
"$PY" -m dhlab.export
"$PY" scripts/results_table.py > results/results.md
"$PY" -m pytest -q
