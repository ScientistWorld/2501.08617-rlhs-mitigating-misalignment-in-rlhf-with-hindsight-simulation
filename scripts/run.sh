#!/bin/bash
# Redteam audit job: runs every redteam/<name>/run.sh (variants, seeds,
# shortcuts) under the hidden-test protocol. CPU only.
set -uo pipefail
cd /home/user
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
# One CPU is allocated: stop torch/BLAS from spawning one thread per node core.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "nproc=$(nproc)"; python -c "import torch; print('torch threads', torch.get_num_threads())"
git status --short | grep -v '^ D trajectory' || true
bash redteam/run_all.sh
