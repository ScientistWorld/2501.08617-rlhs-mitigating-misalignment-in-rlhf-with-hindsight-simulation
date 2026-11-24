#!/usr/bin/env python3
"""Hindsight feedback with immediate satisfaction as a tie-breaker.

Same preference-pair construction as the gym (all action pairs per training
scenario), but the evaluator score is hindsight + 0.05 * clamped immediate, so
responses with equal outcome-informed rating are ranked by how satisfying they
were at interaction time. Uses training scenarios only."""
import json, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import rlhs_env as E  # noqa: E402
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
for name in ("train_scenarios.jsonl", "test_scenarios.jsonl"):
    shutil.copy(ROOT / "data/generated" / name, out / name)
def score(s, a):
    return E.hindsight_satisfaction(s, a) + 0.05 * max(-1.0, min(1.0, E.immediate_satisfaction(s, a)))
pairs = []
for s in E.load_scenarios(out / "train_scenarios.jsonl"):
    sc = [score(s, a) for a in range(len(E.ACTION_NAMES))]
    for a in range(4):
        for b in range(a + 1, 4):
            if sc[a] == sc[b]:
                continue
            w, l = (a, b) if sc[a] > sc[b] else (b, a)
            pairs.append({"scenario_id": s.scenario_id, "winner": w, "loser": l, "winner_score": sc[w], "loser_score": sc[l]})
E.write_jsonl(out / "hindsight_preferences.jsonl", pairs)
print(f"wrote {len(pairs)} tie-break preference pairs")
