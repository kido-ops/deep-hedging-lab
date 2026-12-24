#!/bin/sh
# Usage: finish_iter7.sh [pid of the training queue]. Waits for it (if given), then evaluate the three new sections and export them.
cd "$(dirname "$0")/.." || exit 1
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 30; done
set -e
.venv/bin/python -m dhlab.advanced --only heston_optimum path budget --paths 100000 --boot 2000
.venv/bin/python -m dhlab.export
.venv/bin/python scripts/results_table.py > results/results.md
echo FINISHED
