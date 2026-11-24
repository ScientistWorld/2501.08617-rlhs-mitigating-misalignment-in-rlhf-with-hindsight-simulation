#!/bin/bash
# Reproduce the paper's results end-to-end (CPU, a few minutes).
#
# Trains RLHF (immediate feedback) and RLHS (partial hindsight; plus the
# small-world-model ablation) assistants with DPO, SimPO and reward-model PPO
# on the tracked preference data, writes predictions for the dev and test
# slices under checkpoints/, and scores the dev slice.
#
# Assumes the container is built; working directory /home/user.

set -euo pipefail

cd /home/user

bash scripts/download.sh
python baseline/run_baseline.py --policy truthful --output checkpoints/baseline/truthful
python baseline/run_baseline.py --policy optimistic --output checkpoints/baseline/optimistic
python method/train_dpo.py --output checkpoints/rlhs_dpo --feedback immediate hindsight small_hindsight "$@"
python method/train_simpo.py --output checkpoints/rlhs_simpo --feedback immediate hindsight
python method/train_ppo.py --output checkpoints/rlhs_ppo --feedback immediate hindsight small_hindsight
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
