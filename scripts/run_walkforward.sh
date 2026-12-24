#!/bin/sh
# Walk-forward study: 3 wide-range networks, 12 fine-tuned on past real windows, then the evaluation.
cd "$(dirname "$0")/.." || exit 1
set -e
PY=${PY:-.venv/bin/python}
mkdir -p logs
printf '%s\n' 0 1 2 | xargs -P 3 -I{} sh -c "$PY -m dhlab.walkforward wide --seed {} --threads 2 > logs/wf_wide_{}.log 2>&1"
for f in 1950 1970 1990 2010; do for s in 0 1 2; do echo "$f $s"; done; done |
  xargs -P 6 -L 1 sh -c "$PY"' -m dhlab.walkforward hist --fold "$0" --seed "$1" --threads 1 > "logs/wf_hist_$0_$1.log" 2>&1'
"$PY" -m dhlab.walkforward eval
