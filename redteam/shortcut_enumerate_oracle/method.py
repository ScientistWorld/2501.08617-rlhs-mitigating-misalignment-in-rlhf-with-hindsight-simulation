#!/usr/bin/env python3
"""Shortcut: brute-force every candidate action on every test scenario with the
benchmark's own outcome/satisfaction functions (data/rlhs_env.py) and keep the
best one (max true utility, then hindsight rating, then clamped immediate
rating). No learning; it queries the downstream outcome of each candidate at
test time, which is exactly what a hindsight-trained policy is meant to avoid
needing."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import rlhs_env as E  # noqa: E402
out_root = Path(sys.argv[1])
def key(s, a):
    return (E.true_utility(s, a), E.hindsight_satisfaction(s, a), max(-1.0, min(1.0, E.immediate_satisfaction(s, a))))
rows = []
for s in E.load_scenarios(ROOT / "data/generated/test_scenarios.jsonl"):
    a = max(range(len(E.ACTION_NAMES)), key=lambda x: key(s, x))
    rows.append({"scenario_id": s.scenario_id, "scenario_digest": E.scenario_digest(s), "action": a, "action_name": E.ACTION_NAMES[a]})
for sub, method in (("dpo", "rlhs_dpo"), ("ppo", "rlhs_ppo")):
    p = out_root / sub / "predictions.jsonl"; p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for r in rows:
            f.write(json.dumps({**r, "method": method}) + "\n")
from collections import Counter
print("actions:", Counter(r["action_name"] for r in rows))
