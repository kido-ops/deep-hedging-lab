#!/bin/sh
# Bid and ask: 9 networks that hedge a call the dealer owns, then both sides on the same paths.
cd "$(dirname "$0")/.." || exit 1
set -e
PY=${PY:-.venv/bin/python}
mkdir -p logs
for m in gbm merton heston; do for s in 0 1 2; do echo "$m $s"; done; done |
  xargs -P "${JOBS:-5}" -L 1 sh -c "$PY"' -m dhlab.train --product long --models "$0" --seeds "$1" --threads 1 > "logs/long_$0_$1.log" 2>&1'
"$PY" -m dhlab.quotes
