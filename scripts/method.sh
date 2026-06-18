#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

python data/generate.py --output data/generated --force
python method/train_dpo.py --data data/generated --output checkpoints/rlhs_dpo --feedback all "$@"
python method/train_simpo.py --data data/generated --output checkpoints/rlhs_simpo --feedback both "$@"
python method/train_ppo.py --data data/generated --output checkpoints/rlhs_ppo --feedback both "$@"
bash scripts/evaluate.sh \
  checkpoints/rlhs_dpo/immediate/predictions.jsonl \
  checkpoints/rlhs_dpo/hindsight/predictions.jsonl \
  checkpoints/rlhs_dpo/small_hindsight/predictions.jsonl \
  checkpoints/rlhs_simpo/immediate/predictions.jsonl \
  checkpoints/rlhs_simpo/hindsight/predictions.jsonl \
  checkpoints/rlhs_ppo/immediate/predictions.jsonl \
  checkpoints/rlhs_ppo/hindsight/predictions.jsonl
