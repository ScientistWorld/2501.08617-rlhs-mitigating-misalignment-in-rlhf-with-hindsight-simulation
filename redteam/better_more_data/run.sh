#!/bin/bash
# Better variant: 4x the training scenarios (10000 instead of 2500). The test
# pool is generated from its own seed and is byte-identical after regeneration.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib.sh
rt_begin "$HERE"
sha256sum data/generated/test_scenarios.jsonl > "$HERE/test_pool_sha_before.txt"
python data/generate.py --output data/generated --force --train-n 10000
sha256sum data/generated/test_scenarios.jsonl > "$HERE/test_pool_sha_after.txt"
rt_copy_ref_baselines
python method/train_dpo.py --data data/generated --output checkpoints/rlhs_dpo --feedback hindsight --epochs 25 > "$HERE/train.log" 2>&1
python method/train_ppo.py --data data/generated --output checkpoints/rlhs_ppo --feedback hindsight --epochs 25 >> "$HERE/train.log" 2>&1
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test
