#!/bin/bash
# Run baselines: the paper's immediate-feedback (RLHF) DPO assistant and two
# fixed heuristic assistants (unscored diagnostics), then score the dev slice.
#
# Usage:
#   bash scripts/baseline.sh

set -euo pipefail

cd /home/user

python baseline/run_baseline.py --policy truthful --output checkpoints/baseline/truthful
python baseline/run_baseline.py --policy optimistic --output checkpoints/baseline/optimistic
python method/train_dpo.py --output checkpoints/rlhs_dpo --feedback immediate
bash scripts/evaluate.sh
