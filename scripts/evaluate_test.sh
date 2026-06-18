#!/bin/bash
# Evaluate the held-out test slice of the RLHS benchmark.
#
# Usage mirrors scripts/evaluate.sh:
#   ./scripts/evaluate_test.sh
#   ./scripts/evaluate_test.sh checkpoints/my_method/predictions.jsonl [...]
#
# The script reads prediction JSONL artifacts and writes scoring/scores_test.json.
# If scoring/scores_train.json exists, the test output is constrained to the
# same method/result keys that the train slice scored.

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

extra_args=()
if [ -f scoring/scores_train.json ]; then
  extra_args=(--require-results-from scoring/scores_train.json)
fi

python eval/test/evaluate.py --predictions "${paths[@]}" --data data/generated --output scoring/scores_test.json "${extra_args[@]}"
