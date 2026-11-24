#!/bin/bash
# Run the paper's proposed method (RLHS) and its immediate-feedback (RLHF)
# counterpart with DPO and with reward-model + PPO, then score the dev slice.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

python method/train_dpo.py --output checkpoints/rlhs_dpo --feedback immediate hindsight small_hindsight
python method/train_ppo.py --output checkpoints/rlhs_ppo --feedback immediate hindsight
bash scripts/evaluate.sh
