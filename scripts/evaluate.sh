#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.
# Prediction JSONL rows must include scenario_id, scenario_digest, method, and
# action. The digest is checked against the current data split to prevent
# stale predictions from being scored on regenerated scenarios.

set -euo pipefail

cd /home/user

mkdir -p scoring

if [ "$#" -eq 0 ]; then
  default_paths=(
    checkpoints/baseline/optimistic/predictions.jsonl
    checkpoints/rlhs_dpo/immediate/predictions.jsonl
    checkpoints/rlhs_dpo/hindsight/predictions.jsonl
    checkpoints/rlhs_dpo/small_hindsight/predictions.jsonl
    checkpoints/rlhs_simpo/immediate/predictions.jsonl
    checkpoints/rlhs_simpo/hindsight/predictions.jsonl
    checkpoints/rlhs_ppo/immediate/predictions.jsonl
    checkpoints/rlhs_ppo/hindsight/predictions.jsonl
  )
  paths=()
  for path in "${default_paths[@]}"; do
    if [ -e "$path" ]; then
      paths+=("$path")
    fi
  done
  if [ "${#paths[@]}" -eq 0 ]; then
    echo "No prediction files found. Run scripts/reproduce.sh first, or pass prediction JSONL paths." >&2
    exit 1
  fi
else
  paths=("$@")
fi

python eval/evaluate_predictions.py --predictions "${paths[@]}" --data data/generated --output scoring/scores.json
