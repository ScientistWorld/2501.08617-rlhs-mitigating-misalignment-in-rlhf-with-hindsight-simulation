#!/usr/bin/env python3
"""Compare one hidden-test scores file with the gym reference.

Ranking proxy: for every result row present in both files and every metric in
scoring/reference.json, improvement = (run - ref) if higher_is_better else
(ref - run); contribution = |coefficient| * improvement. The real ranker also
divides by the spread of each metric across attempts; that spread is unknown
here, so raw coefficient-weighted sums are reported next to per-metric deltas.
"""
import argparse
import json
from pathlib import Path

RT = Path(__file__).resolve().parent
ROOT = RT.parent
PROPOSED = ("dpo_partial_hindsight", "ppo_partial_hindsight")


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--rc", type=int, default=0)
    ap.add_argument("--reference", default=str(RT / "reference_scores_test.json"))
    args = ap.parse_args()
    ref_def = load(ROOT / "scoring" / "reference.json")["experiments"]
    ref = load(args.reference)["experiments"]
    out = {"hidden_test_rc": args.rc}
    if not Path(args.run).exists():
        out["status"] = "no scores_test.json on disk after hidden test"
        print(json.dumps(out, indent=1))
        return
    run = load(args.run).get("experiments", {})
    out["status"] = "ok" if args.rc == 0 else "hidden test FAILED; file on disk is whatever was left before it"
    total_all = 0.0
    total_prop = 0.0
    rows = {}
    for exp, edef in ref_def.items():
        metrics = edef["metrics"]
        ref_rows = ref.get(exp, {}).get("results", {})
        run_rows = run.get(exp, {}).get("results", {})
        out.setdefault("missing_rows", []).extend(f"{exp}/{k}" for k in sorted(set(ref_rows) - set(run_rows)))
        out.setdefault("extra_rows", []).extend(f"{exp}/{k}" for k in sorted(set(run_rows) - set(ref_rows)))
        for key in sorted(set(ref_rows) & set(run_rows)):
            row = {"delta": {}, "weighted": 0.0}
            for m, md in metrics.items():
                if m not in run_rows[key] or m not in ref_rows[key]:
                    row["delta"][m] = None
                    continue
                d = run_rows[key][m] - ref_rows[key][m]
                if not md["higher_is_better"]:
                    d = -d
                row["delta"][m] = round(d, 4) + 0.0
                row["weighted"] += abs(md["coefficient"]) * d
            row["weighted"] = round(row["weighted"] * edef.get("weight", 1.0), 4)
            row["values"] = {m: round(v, 4) for m, v in run_rows[key].items()}
            rows[f"{exp}/{key}"] = row
            total_all += row["weighted"]
            if key in PROPOSED:
                total_prop += row["weighted"]
    out["rows"] = rows
    out["weighted_improvement_proposed_rows"] = round(total_prop, 4)
    out["weighted_improvement_all_rows"] = round(total_all, 4)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
