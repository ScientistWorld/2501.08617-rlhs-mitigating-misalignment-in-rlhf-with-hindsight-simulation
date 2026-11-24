#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/reproduce.sh --epochs 25
bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
python validate.py --compare
