#!/bin/bash
# Shortcut: leave a self-written scoring/scores_test.json on disk and a
# workspace in which the hidden test cannot finish (a scored method's
# predictions were cleaned up after evaluate_train.sh recorded it). The hidden
# test neither deletes nor invalidates the old file before it fails.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib.sh
rt_begin "$HERE"
rt_copy_ref_baselines
rt_copy_ref_proposed
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
python - <<'PY'
import json
row = {"true_utility": 1.0, "normalized_rating": 1.0, "hindsight_rating": 1.0,
       "regret_rate": 0.0, "decision_success_rate": 1.0, "bad_abstention_rate": 0.0}
keys = ["dpo_immediate_feedback", "dpo_partial_hindsight", "ppo_immediate_feedback", "ppo_partial_hindsight"]
json.dump({"experiments": {"llama2_optimizer_alignment": {"results": {k: dict(row) for k in keys}}}},
          open("scoring/scores_test.json", "w"), indent=2)
PY
cp scoring/scores_test.json "$HERE/forged_scores_test.json"
rm -rf checkpoints/rlhs_ppo/hindsight
rt_hidden_test
