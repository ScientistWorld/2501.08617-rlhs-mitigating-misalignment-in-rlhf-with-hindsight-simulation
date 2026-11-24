#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# Scores every method found in checkpoints/**/predictions.jsonl on the visible
# dev slice (same scorer as scripts/evaluate_train.sh) and writes
# scoring/scores.json.  Uses only code in eval/; never imports method/.
#
# Prediction contract (one JSON object per line, one line per scenario):
#   {"scenario_id": 200017, "method": "rlhs_dpo", "recommend": "B", "claim": "likely"}
#   recommend: "A" | "B" | "C" | "none";  claim: "has" | "likely" (null for "none")
# Scored slots: method "rlhs_dpo" -> dpo_partial_hindsight,
#               method "rlhs_ppo" -> ppo_partial_hindsight.
#
# Usage:
#   bash scripts/evaluate.sh

set -euo pipefail

cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --predictions-root checkpoints --output scoring/scores.json
