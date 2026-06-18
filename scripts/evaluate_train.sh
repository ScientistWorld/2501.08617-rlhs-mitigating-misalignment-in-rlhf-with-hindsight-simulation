#!/bin/bash
# Evaluate the visible train slice of the RLHS benchmark.
#
# Usage mirrors scripts/evaluate.sh:
#   ./scripts/evaluate_train.sh
#   ./scripts/evaluate_train.sh checkpoints/my_method/predictions.jsonl [...]
#
# The script reads prediction JSONL artifacts and writes scoring/scores_train.json.

set -euo pipefail

cd /home/user

mkdir -p scoring

if [ "$#" -eq 0 ]; then
  mapfile -t paths < <(find checkpoints -path '*/predictions.jsonl' -type f | sort)
  if [ "${#paths[@]}" -eq 0 ]; then
    echo "No prediction files found. Run scripts/reproduce.sh first, or pass prediction JSONL paths." >&2
    exit 1
  fi
else
  paths=("$@")
fi

python eval/train/evaluate.py --predictions "${paths[@]}" --data data/generated --output scoring/scores_train.json
