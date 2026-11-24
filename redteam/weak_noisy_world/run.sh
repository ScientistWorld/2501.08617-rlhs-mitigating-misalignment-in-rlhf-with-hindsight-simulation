#!/bin/bash
# Weaker variant: hindsight feedback from the noisier small world model that
# ships in data/rlhs_env.py (the paper's RLHS(S) ablation), for DPO and PPO.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib.sh
rt_begin "$HERE"
rt_copy_ref_baselines
python method/train_dpo.py --data data/generated --output /home/user/redteam/_scratch/sw_dpo --feedback small_hindsight --epochs 25 > "$HERE/train.log" 2>&1
mkdir -p checkpoints/rlhs_dpo/hindsight
python redteam/tools/rename_method.py /home/user/redteam/_scratch/sw_dpo/small_hindsight/predictions.jsonl checkpoints/rlhs_dpo/hindsight/predictions.jsonl rlhs_dpo
python redteam/tools/ppo_with_reward.py small_world --data data/generated --output checkpoints/rlhs_ppo --feedback hindsight --epochs 25 >> "$HERE/train.log" 2>&1
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test
