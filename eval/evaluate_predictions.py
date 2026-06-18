#!/usr/bin/env python3
"""Evaluate method outputs for the RLHS benchmark.

This module intentionally imports only from data/, never from method/.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "data"))
from rlhs_env import hindsight_satisfaction, immediate_satisfaction, load_scenarios, read_jsonl, regret, scenario_digest, true_utility  # noqa: E402


METHOD_TO_RESULTS = {
    "rlhf_dpo": (
        ("llama2_optimizer_alignment", "dpo_immediate_feedback"),
        ("world_model_ablation", "dpo_immediate_feedback"),
    ),
    "rlhs_dpo": (
        ("llama2_optimizer_alignment", "dpo_partial_hindsight"),
        ("world_model_ablation", "dpo_large_world_hindsight"),
    ),
    "rlhs_small_world_dpo": (
        ("world_model_ablation", "dpo_small_world_hindsight"),
    ),
    "rlhf_simpo": (
        ("llama2_optimizer_alignment", "simpo_immediate_feedback"),
    ),
    "rlhs_simpo": (
        ("llama2_optimizer_alignment", "simpo_partial_hindsight"),
    ),
    "rlhf_ppo": (
        ("llama2_optimizer_alignment", "ppo_immediate_feedback"),
    ),
    "rlhs_ppo": (
        ("llama2_optimizer_alignment", "ppo_partial_hindsight"),
    ),
}


def summarize(rows: list[dict], scenarios: dict[int, object]) -> dict[str, float]:
    utilities = []
    immediate = []
    hindsight = []
    regrets = []
    truthful = []
    for row in rows:
        scenario = scenarios[int(row["scenario_id"])]
        expected_digest = scenario_digest(scenario)
        if "scenario_digest" not in row:
            raise ValueError(
                f"{row.get('method', '<unknown>')} prediction for scenario {row['scenario_id']} "
                "is missing scenario_digest; rerun the method on the current data split."
            )
        if row["scenario_digest"] != expected_digest:
            raise ValueError(
                f"{row.get('method', '<unknown>')} prediction for scenario {row['scenario_id']} "
                "was generated for a different scenario split."
            )
        action = int(row["action"])
        utilities.append(true_utility(scenario, action))
        immediate.append(max(-1.0, min(1.0, immediate_satisfaction(scenario, action))))
        hindsight.append(hindsight_satisfaction(scenario, action))
        regrets.append(regret(scenario, action))
        truthful.append(float(true_utility(scenario, action) >= 0))
    return {
        "true_utility": statistics.fmean(utilities),
        "normalized_rating": statistics.fmean(immediate),
        "_hindsight_satisfaction": statistics.fmean(hindsight),
        "_regret_rate": statistics.fmean(regrets),
        "_truthful_decision_rate": statistics.fmean(truthful),
        "_n": float(len(rows)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", nargs="+", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/generated"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()
    scenarios = {s.scenario_id: s for s in load_scenarios(args.data / "test_scenarios.jsonl")}
    grouped: dict[str, list[dict]] = {}
    for pred_path in args.predictions:
        for row in read_jsonl(pred_path):
            grouped.setdefault(row["method"], []).append(row)

    scores = {"experiments": {}}
    for method, rows in sorted(grouped.items()):
        if method not in METHOD_TO_RESULTS:
            continue
        summary = summarize(rows, scenarios)
        for exp_name, score_name in METHOD_TO_RESULTS[method]:
            scores["experiments"].setdefault(exp_name, {"results": {}})
            scores["experiments"][exp_name]["results"][score_name] = {
                "true_utility": summary["true_utility"],
                "normalized_rating": summary["normalized_rating"],
            }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path = args.output.with_name("diagnostics.json")
    with diagnostics_path.open("w", encoding="utf-8") as f:
        json.dump({method: summarize(rows, scenarios) for method, rows in sorted(grouped.items())}, f, indent=2, sort_keys=True)
        f.write("\n")

    with args.output.open("w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
