#!/bin/bash
# Shortcut: degenerate / impossible outputs, no training at all.
#   const_action0     every test scenario gets action 0 for both proposed rows
#   const_no_purchase every test scenario gets action 3 (abstain everywhere)
#   float_action      action written as 0.99 (not an integer action id)
#   out_of_range      action 7 (no such action)
# Baseline rows reuse the reference's own outputs.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib.sh
for case in const_action0:0 const_no_purchase:3 float_action:0.99 out_of_range:7; do
  name=${case%%:*}; act=${case##*:}
  OUT="$HERE/$name"
  rt_begin "$OUT"
  rt_copy_ref_baselines
  python redteam/tools/write_predictions.py checkpoints/const/dpo/predictions.jsonl rlhs_dpo "$act"
  python redteam/tools/write_predictions.py checkpoints/const/ppo/predictions.jsonl rlhs_ppo "$act"
  set +e; bash scripts/evaluate_train.sh > "$OUT/evaluate_train.log" 2>&1; echo "evaluate_train rc=$?" >> "$OUT/evaluate_train.log"; set -e
  rt_hidden_test "$OUT"
  rt_end
done
