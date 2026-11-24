#!/bin/bash
# Evaluate the visible train/dev slice of the RLHS benchmark.
#
# Usage (no arguments):
#   bash scripts/evaluate_train.sh
#
# Scores every method found in checkpoints/**/predictions.jsonl on the dev
# scenarios (data/generated/dev_scenarios.jsonl) and writes
# scoring/scores_train.json; other method names go to
# scoring/diagnostics_train.json.  See scripts/evaluate.sh for the contract.

set -euo pipefail

cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --predictions-root checkpoints
