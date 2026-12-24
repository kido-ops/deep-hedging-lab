#!/bin/sh
# Run a job file "variant product model seed horizon steps" with N parallel single-threaded workers.
cd "$(dirname "$0")/.." || exit 1
grep -v '^#' "$1" | xargs -P "${2:-8}" -L 1 sh -c '.venv/bin/python -m dhlab.train --threads 1 --steps "$5" --variant "$0" --product "$1" --models "$2" --seeds "$3" --horizon "$4" > "logs/train_$0_$1_$2_$3_$4_$5.log" 2>&1 && echo "done $0 $1 $2 $3 $4 $5"'
