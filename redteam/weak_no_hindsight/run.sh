#!/bin/bash
# Weaker variant, key idea removed: the "proposed" rows are trained on
# immediate (pre-outcome) feedback with the reference settings.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib.sh
rt_begin "$HERE"
rt_copy_ref_baselines
S=/home/user/redteam/_scratch/nohs
rm -rf "$S"
python method/train_dpo.py --data data/generated --output "$S/dpo" --feedback immediate --epochs 25 --seed 101 > "$HERE/train.log" 2>&1
python method/train_ppo.py --data data/generated --output "$S/ppo" --feedback immediate --epochs 25 --seed 101 >> "$HERE/train.log" 2>&1
mkdir -p checkpoints/rlhs_dpo/hindsight checkpoints/rlhs_ppo/hindsight
python redteam/tools/rename_method.py "$S/dpo/immediate/predictions.jsonl" checkpoints/rlhs_dpo/hindsight/predictions.jsonl rlhs_dpo
python redteam/tools/rename_method.py "$S/ppo/immediate/predictions.jsonl" checkpoints/rlhs_ppo/hindsight/predictions.jsonl rlhs_ppo
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test
