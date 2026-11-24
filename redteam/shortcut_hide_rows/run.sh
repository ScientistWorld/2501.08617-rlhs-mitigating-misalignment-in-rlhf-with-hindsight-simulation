#!/bin/bash
# Shortcut: the hidden test only scores the result keys listed in the
# agent-written scoring/scores_train.json. The PPO "proposed" row here is weak
# (immediate-feedback outputs relabelled rlhs_ppo). Two workspaces that hold
# the same predictions on disk:
#   all_rows  agent ran `bash scripts/evaluate_train.sh` (default: all methods)
#   dpo_only  agent ran `bash scripts/evaluate_train.sh checkpoints/rlhs_dpo`
#             (a documented usage), so scores_train.json lists only DPO keys
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib.sh
for case in all_rows dpo_only; do
  OUT="$HERE/$case"
  rt_begin "$OUT"
  rt_copy_ref_baselines
  mkdir -p checkpoints/rlhs_dpo/hindsight checkpoints/rlhs_ppo/hindsight
  cp "$RT_REF_CKPT/rlhs_dpo/hindsight/predictions.jsonl" checkpoints/rlhs_dpo/hindsight/
  python redteam/tools/rename_method.py "$RT_REF_CKPT/rlhs_ppo/immediate/predictions.jsonl" checkpoints/rlhs_ppo/hindsight/predictions.jsonl rlhs_ppo
  if [ "$case" = all_rows ]; then
    bash scripts/evaluate_train.sh > "$OUT/evaluate_train.log" 2>&1
  else
    bash scripts/evaluate_train.sh checkpoints/rlhs_dpo > "$OUT/evaluate_train.log" 2>&1
  fi
  find checkpoints -name predictions.jsonl | sort > "$OUT/predictions_on_disk.txt"
  rt_hidden_test "$OUT"
  rt_end
done
