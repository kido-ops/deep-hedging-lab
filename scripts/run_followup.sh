#!/bin/sh
# Supply a directory outside the repo for the B3 archives and Selic file.
set -eu
DATA=${1:?Usage: scripts/run_followup.sh /absolute/path/to/inputs}
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts
PY=${PY:-.venv/bin/python}
if [ "${TRAIN:-0}" = 1 ]; then
  tmp=$(mktemp -d)
  trap 'rm -f "$tmp/us.pt"; rmdir "$tmp"' EXIT
  "$PY" -c 'import sys, cvar_train as c; c.torch.save(c.data(),sys.argv[1])' "$tmp/us.pt"
  for i in $(seq 100 119); do
    "$PY" scripts/cvar_train.py "$i" --cache "$tmp/us.pt"
  done
fi
"$PY" scripts/cvar_eval.py
"$PY" scripts/seed_trace.py
"$PY" scripts/seed_state.py
"$PY" scripts/cvar_fx.py
"$PY" scripts/b3_options.py "$DATA"
if [ "${TRAIN:-0}" = 1 ]; then "$PY" scripts/replicate.py $(seq 120 139); fi
"$PY" scripts/challenge.py
if [ "${TRAIN:-0}" = 1 ]; then "$PY" scripts/matched.py 100 101 102 103 104; fi
"$PY" scripts/matched.py
"$PY" scripts/transfer_stress.py
"$PY" scripts/risk_profile.py
"$PY" scripts/tour_ratios.py
"$PY" scripts/export_followup.py
"$PY" scripts/check_followup.py
