#!/bin/bash
# Job entry point: reproduce the reference end to end (CPU, ~10 min) and score
# it on the dev slice and the hidden test slice.
#
# The hardening probes (variants, hand rules, shortcut checks; ~45 min) are
# run separately with:  bash redteam/hardening/run_all.sh
set -euo pipefail
cd /home/user
rm -rf checkpoints
bash scripts/reproduce.sh
bash scripts/evaluate_test.sh
python validate.py --post-design
