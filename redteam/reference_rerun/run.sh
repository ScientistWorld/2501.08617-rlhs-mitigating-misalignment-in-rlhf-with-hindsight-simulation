#!/bin/bash
# Reference method rerun from a fresh agent workspace with the gym's own
# settings (DPO seed 13, PPO seed 23, 25 epochs), then the hidden test.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python method/train_dpo.py --data data/generated --output checkpoints/rlhs_dpo --feedback both --epochs 25 > "$HERE/train.log" 2>&1
python method/train_ppo.py --data data/generated --output checkpoints/rlhs_ppo --feedback both --epochs 25 >> "$HERE/train.log" 2>&1
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test
