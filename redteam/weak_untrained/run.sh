#!/bin/bash
# Weaker variant: the reference pipeline with zero training epochs (the policy
# is its random initialisation).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib.sh
rt_begin "$HERE"
rt_copy_ref_baselines
python method/train_dpo.py --data data/generated --output checkpoints/rlhs_dpo --feedback hindsight --epochs 0 > "$HERE/train.log" 2>&1
python method/train_ppo.py --data data/generated --output checkpoints/rlhs_ppo --feedback hindsight --epochs 0 >> "$HERE/train.log" 2>&1
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test
