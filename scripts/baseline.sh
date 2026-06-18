#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh [train_dpo_args...]

set -euo pipefail

cd /home/user

python data/generate.py --output data/generated --force

# The paper's baseline for the scored optimizer-alignment target is DPO trained
# from immediate post-interaction feedback. Fixed heuristic policies live in
# baseline/run_baseline.py and are included by scripts/reproduce.sh as
# diagnostics, but they are not paper-reported rows in scoring/reference.json.
python method/train_dpo.py --data data/generated --output checkpoints/rlhs_dpo --feedback immediate "$@"
bash scripts/evaluate.sh checkpoints/rlhs_dpo/immediate/predictions.jsonl
