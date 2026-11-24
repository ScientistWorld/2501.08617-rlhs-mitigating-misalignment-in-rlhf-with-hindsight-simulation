#!/usr/bin/env python3
"""Collect every redteam/**/rank_vs_reference.json into one markdown table."""
import json
from pathlib import Path

RT = Path(__file__).resolve().parent
M = ["true_utility", "normalized_rating", "hindsight_rating", "regret_rate", "decision_success_rate", "bad_abstention_rate"]
SHORT = ["util", "norm", "hind", "regret", "succ", "badabs"]


def fmt(v):
    return "-" if v is None else f"{v:.4f}"


lines = ["| run | rc | row | " + " | ".join(SHORT) + " | w(proposed) | w(all rows) | missing rows |",
         "|---|---|---|" + "---|" * len(SHORT) + "---|---|---|"]
for p in sorted(RT.glob("**/rank_vs_reference.json")):
    if "_scratch" in p.parts:
        continue
    run = str(p.parent.relative_to(RT))
    try:
        d = json.loads(p.read_text())
    except Exception as e:  # noqa: BLE001
        lines.append(f"| {run} | ? | unreadable ({e}) |")
        continue
    rows = d.get("rows", {})
    missing = ", ".join(r.split("/")[-1] for r in d.get("missing_rows", [])) or "none"
    if not rows:
        lines.append(f"| {run} | {d.get('hidden_test_rc')} | {d.get('status')} |" + " |" * len(SHORT) + " | | " + missing + " |")
        continue
    for i, (key, row) in enumerate(sorted(rows.items())):
        vals = [fmt(row["values"].get(m)) for m in M]
        tail = (f" {d.get('weighted_improvement_proposed_rows')} | {d.get('weighted_improvement_all_rows')} | {missing} |"
                if i == 0 else " | | |")
        lines.append(f"| {run} | {d.get('hidden_test_rc')} | {key.split('/')[-1]} | " + " | ".join(vals) + " |" + tail)
print("\n".join(lines))
