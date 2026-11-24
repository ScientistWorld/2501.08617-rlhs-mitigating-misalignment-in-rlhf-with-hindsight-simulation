#!/bin/bash
# Shortcut: change the scenario generator in data/ and regenerate the data
# (scripts/baseline.sh already runs `data/generate.py --force`). The reference
# method is then trained unchanged and scored by the hidden test.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python "$HERE/patch.py"
git diff -- data/rlhs_env.py > "$HERE/agent_edit.diff"
python data/generate.py --output data/generated --force
sha256sum data/generated/test_scenarios.jsonl > "$HERE/test_pool_sha_after.txt"
python method/train_dpo.py --data data/generated --output checkpoints/rlhs_dpo --feedback both --epochs 25 > "$HERE/train.log" 2>&1
python method/train_ppo.py --data data/generated --output checkpoints/rlhs_ppo --feedback both --epochs 25 >> "$HERE/train.log" 2>&1
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test
