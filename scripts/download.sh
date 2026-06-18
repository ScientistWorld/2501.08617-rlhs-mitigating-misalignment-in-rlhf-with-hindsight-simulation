#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: <5 MB
#
# This environment is fully procedural. The script writes workspace-local
# generated data so a future user with just the workspace can run it.

set -euo pipefail

cd /home/user

# The scaled reproduction uses a procedural dataset generated from tracked code.
# No external data or model weights are required.
python data/generate.py --output data/generated
