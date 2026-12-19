#!/usr/bin/env bash
# Waits for every network in jobs_all.txt to exist, then runs the evaluation pipeline (used during development).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
want=$(grep -v '^#' scripts/jobs_all.txt | grep -c .)
while [ "$(ls models/*.pt | wc -l)" -lt "$want" ] || pgrep -f "[d]hlab.train" > /dev/null; do sleep 120; done
"$PY" -m dhlab.study --paths 100000 --boot 2000 > logs/study.log 2>&1
"$PY" -m dhlab.extensions --paths 100000 --boot 2000 > logs/extensions.log 2>&1
"$PY" -m dhlab.advanced --paths 100000 --boot 2000 > logs/advanced.log 2>&1
"$PY" -m dhlab.export
"$PY" scripts/results_table.py > results/results.md
echo "pipeline done"
