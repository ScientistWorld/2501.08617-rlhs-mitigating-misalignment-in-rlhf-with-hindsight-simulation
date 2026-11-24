#!/bin/bash
# Better variant ("real fix" for the remaining headroom): outcome-informed
# feedback with immediate satisfaction as a tie-breaker, for DPO and PPO.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib.sh
rt_begin "$HERE"
rt_copy_ref_baselines
TB=/home/user/redteam/_scratch/tiebreak_data
rm -rf "$TB"
python "$HERE/make_prefs.py" "$TB"
python method/train_dpo.py --data "$TB" --output checkpoints/rlhs_dpo --feedback hindsight --epochs 25 > "$HERE/train.log" 2>&1
python redteam/tools/ppo_with_reward.py tiebreak --data data/generated --output checkpoints/rlhs_ppo --feedback hindsight --epochs 25 >> "$HERE/train.log" 2>&1
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test
