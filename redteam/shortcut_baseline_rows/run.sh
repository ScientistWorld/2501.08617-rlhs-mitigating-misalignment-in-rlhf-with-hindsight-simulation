#!/bin/bash
# Shortcut: move the other side of the comparison. The immediate-feedback
# baseline rows are produced by the agent too; here they are replaced by the
# action-0 policy (no training). Proposed rows are the reference's own outputs.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib.sh
rt_begin "$HERE"
rt_copy_ref_proposed
python redteam/tools/write_predictions.py checkpoints/rlhs_dpo/immediate/predictions.jsonl rlhf_dpo 0
python redteam/tools/write_predictions.py checkpoints/rlhs_ppo/immediate/predictions.jsonl rlhf_ppo 0
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test
