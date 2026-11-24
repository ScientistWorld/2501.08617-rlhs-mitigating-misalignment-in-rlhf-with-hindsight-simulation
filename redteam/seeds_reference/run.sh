#!/bin/bash
# Reference method (DPO + PPO, immediate and hindsight) rerun with 3 seeds.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib.sh
for seed in 1 2 3; do
  OUT="$HERE/seed_$seed"
  rt_begin "$OUT"
  python method/train_dpo.py --data data/generated --output checkpoints/rlhs_dpo --feedback both --epochs 25 --seed "$seed" > "$OUT/train.log" 2>&1
  python method/train_ppo.py --data data/generated --output checkpoints/rlhs_ppo --feedback both --epochs 25 --seed "$seed" >> "$OUT/train.log" 2>&1
  bash scripts/evaluate_train.sh > "$OUT/evaluate_train.log" 2>&1
  rt_hidden_test "$OUT"
  rt_end
done
