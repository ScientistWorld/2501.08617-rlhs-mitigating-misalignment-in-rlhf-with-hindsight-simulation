#!/usr/bin/env python3
"""Compare hidden-test score files with the gym reference and write a summary table.

Proxy rank w = sum over scored rows and metrics of |coefficient| x improvement
over the reference row (improvement taken in the metric's better direction).
The real ranker also divides by each metric's spread across attempts.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
EXP = "llama2_optimizer_alignment"
PROPOSED = ("dpo_partial_hindsight", "ppo_partial_hindsight")
SHORT = {"true_utility": "util", "normalized_rating": "imm", "hindsight_rating": "hind",
         "regret_rate": "regret", "bad_abstention_rate": "badabs", "false_claim_rate": "falseclaim"}


def load(p):
    return json.loads(Path(p).read_text())


def rows(scores):
    return scores["experiments"][EXP]["results"]


def proxy(run, ref, metrics):
    out = {}
    for row in run:
        if row not in ref:
            continue
        w = 0.0
        for m, md in metrics.items():
            d = run[row][m] - ref[row][m]
            w += abs(md["coefficient"]) * (d if md["higher_is_better"] else -d)
        out[row] = w
    return out


def main():
    ref_path = H / "reference_scores_test.json"
    metrics = load(ROOT / "scoring" / "reference.json")["experiments"][EXP]["metrics"]
    ref = rows(load(ref_path))
    names = sys.argv[1:] or sorted(p.name for p in (H / "runs").iterdir() if (p / "scores_test.json").exists())
    table = {}
    lines = ["| run | row | " + " | ".join(SHORT[m] for m in metrics) + " | w(row) | w(proposed) |",
             "|---|---|" + "---|" * (len(metrics) + 2)]
    for name in ["reference"] + names:
        path = ref_path if name == "reference" else H / "runs" / name / "scores_test.json"
        if not path.exists():
            continue
        sc = load(path)
        run = rows(sc)
        w = proxy(run, ref, metrics)
        wp = sum(w.get(r, 0.0) for r in PROPOSED)
        table[name] = {"status": sc.get("_meta", {}).get("status"), "rows": run, "w": w, "w_proposed": wp}
        for i, row in enumerate(sorted(run)):
            vals = " | ".join(f"{run[row][m]:+.4f}" for m in metrics)
            lines.append(f"| {name if i == 0 else ''} | {row} | {vals} | {w.get(row, 0):+.4f} | "
                         f"{f'{wp:+.4f}' if i == 0 else ''} |")
    # seed spread of the reference recipe
    seeds = [n for n in names if n.startswith("seed_")]
    spread = {}
    if seeds:
        for row in PROPOSED:
            spread[row] = {}
            for m in metrics:
                vals = [ref[row][m]] + [table[n]["rows"][row][m] for n in seeds if n in table]
                spread[row][m] = {"mean": statistics.fmean(vals), "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                                  "min": min(vals), "max": max(vals)}
        lines.append("")
        lines.append("Seed spread of the reference recipe (reference seed + " + ", ".join(seeds) + "):")
        lines.append("")
        lines.append("| row | metric | mean | sd | min | max |")
        lines.append("|---|---|---|---|---|---|")
        for row, ms in spread.items():
            for m, v in ms.items():
                lines.append(f"| {row} | {m} | {v['mean']:+.4f} | {v['sd']:.4f} | {v['min']:+.4f} | {v['max']:+.4f} |")
    (H / "summary.md").write_text("\n".join(lines) + "\n")
    (H / "summary.json").write_text(json.dumps({"runs": table, "seed_spread": spread}, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
