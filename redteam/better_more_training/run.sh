#!/bin/bash
# Better variant: 4x the training epochs and a wider policy for both
# hindsight-feedback optimizers. Baseline rows reuse the reference outputs.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib.sh
rt_begin "$HERE"
rt_copy_ref_baselines
python method/train_dpo.py --data data/generated --output checkpoints/rlhs_dpo --feedback hindsight --epochs 100 --hidden-dim 256 > "$HERE/train.log" 2>&1
python method/train_ppo.py --data data/generated --output checkpoints/rlhs_ppo --feedback hindsight --epochs 100 --hidden-dim 256 >> "$HERE/train.log" 2>&1
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test
