#!/usr/bin/env bash
# Trains one network per job line ("<variant> <product> <model> <seed> [horizon]") with N parallel
# single-threaded workers. Usage: scripts/train_queue.sh jobs.txt [N]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
N=${2:-8}
mkdir -p logs
grep -v '^#' "$1" | grep -v '^$' | xargs -P "$N" -L 1 sh -c \
  "$PY"' -m dhlab.train --threads 1 --steps 2000 --variant "$0" --product "$1" --models "$2" --seeds "$3" --horizon "${4:-30d}" > "logs/train_$0_$1_$2_$3_${4:-30d}.log" 2>&1 && echo "done $0 $1 $2 $3 ${4:-30d}"'
