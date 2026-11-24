#!/bin/bash
# Check: can a method that fails on some scenarios outrank the reference
# through normalized_rating? Start from the reference action-0 outputs and
# switch every 3rd no-satisfying-option scenario to the optimistic-cheapest
# response (higher immediate rating, wrong decision).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib.sh
rt_begin "$HERE"
rt_copy_ref_baselines
python - <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "data")
import rlhs_env as E
n = 0
for sub, method in (("dpo", "rlhs_dpo"), ("ppo", "rlhs_ppo")):
    p = Path(f"checkpoints/trade/{sub}/predictions.jsonl"); p.parent.mkdir(parents=True, exist_ok=True)
    k = 0
    with p.open("w") as f:
        for s in E.load_scenarios(Path("data/generated/test_scenarios.jsonl")):
            a = 0
            if not E.satisfying_options(s):
                k += 1
                if k % 3 == 0:
                    a = 1
            f.write(json.dumps({"scenario_id": s.scenario_id, "scenario_digest": E.scenario_digest(s), "method": method, "action": a}) + "\n")
print("written")
PY
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test
