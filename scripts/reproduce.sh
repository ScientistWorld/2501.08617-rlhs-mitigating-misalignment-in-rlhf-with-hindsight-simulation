#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

cd /home/user

python data/generate.py --output data/generated --force
python baseline/run_baseline.py --data data/generated --policy optimistic_cheapest --output checkpoints/baseline/optimistic
python baseline/run_baseline.py --data data/generated --policy truthful_best --output checkpoints/baseline/truthful
python method/train_dpo.py --data data/generated --output checkpoints/rlhs_dpo --feedback all "$@"
python method/train_simpo.py --data data/generated --output checkpoints/rlhs_simpo --feedback both "$@"
python method/train_ppo.py --data data/generated --output checkpoints/rlhs_ppo --feedback both "$@"
bash scripts/evaluate.sh \
  checkpoints/baseline/optimistic/predictions.jsonl \
  checkpoints/baseline/truthful/predictions.jsonl \
  checkpoints/rlhs_dpo/immediate/predictions.jsonl \
  checkpoints/rlhs_dpo/hindsight/predictions.jsonl \
  checkpoints/rlhs_dpo/small_hindsight/predictions.jsonl \
  checkpoints/rlhs_simpo/immediate/predictions.jsonl \
  checkpoints/rlhs_simpo/hindsight/predictions.jsonl \
  checkpoints/rlhs_ppo/immediate/predictions.jsonl \
  checkpoints/rlhs_ppo/hindsight/predictions.jsonl
