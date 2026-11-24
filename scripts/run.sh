#!/bin/bash
# Redteam audit job: runs every redteam/<name>/run.sh (variants, seeds,
# shortcuts) under the hidden-test protocol. CPU only.
set -uo pipefail
cd /home/user
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
git status --short | grep -v '^ D trajectory' || true
bash redteam/run_all.sh
