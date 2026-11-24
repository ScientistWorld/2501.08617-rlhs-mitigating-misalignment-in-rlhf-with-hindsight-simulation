#!/bin/bash
# Job entry point: full reference reproduction plus the hardening probes
# (variants, hand rules, shortcut checks through the hidden test).
set -euo pipefail
cd /home/user
bash redteam/hardening/run_all.sh
