#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: 0 GB
# Estimated disk usage: ~12 MB (tracked in git)
#
# Nothing is fetched: the environment is procedural and needs no external
# dataset or pretrained weights.  Every data artifact the method uses
# (data/generated/*.jsonl, built once by the gym designer from the hidden
# world in eval/test/build.py) is tracked in git, so a fresh clone already
# contains it.  Python packages are installed by environment/setup.sh.
# This script only checks that the tracked data is intact.

set -euo pipefail

cd /home/user

python - <<'PY'
import sys
sys.path.insert(0, "data")
from rlhs_data import verify_manifest
verify_manifest()
print("data/generated: sha256 OK")
PY
