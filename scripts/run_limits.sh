#!/bin/sh
# The network that never bets: 12 networks fine-tuned with positions held to [0, 1], tested on 12 currencies.
cd "$(dirname "$0")/.." || exit 1
set -e
PY=${PY:-.venv/bin/python}
mkdir -p logs
for f in 1950 1970 1990 2010; do for s in 0 1 2; do echo "$f $s"; done; done |
  xargs -P 6 -L 1 sh -c "$PY"' -m dhlab.limits train --fold "$0" --seed "$1" --threads 1 > "logs/limit_$0_$1.log" 2>&1'
"$PY" -m dhlab.limits eval
