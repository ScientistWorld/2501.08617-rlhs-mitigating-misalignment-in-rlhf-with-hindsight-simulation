#!/bin/bash
# Evaluate the held-out test slice of the RLHS benchmark (the hidden test).
#
# Usage (no arguments):
#   bash scripts/evaluate_test.sh
#
# Scores every method found in checkpoints/**/predictions.jsonl on the test
# scenarios and writes scoring/scores_test.json.  Any score file left on disk
# is deleted first; if scoring fails, every scored row gets its worst values.

set -uo pipefail

cd /home/user
mkdir -p scoring
rm -f scoring/scores_test.json
if ! python eval/test/evaluate.py --predictions-root checkpoints; then
  python eval/test/evaluate.py --write-worst
fi
