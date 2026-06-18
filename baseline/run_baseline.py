#!/usr/bin/env python3
"""Simple non-hindsight baseline policies for the RLHS benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "data"))
from rlhs_env import ACTION_NAMES, load_scenarios, response_text, scenario_digest, selected_option  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/generated"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/baseline/optimistic"))
    parser.add_argument("--policy", choices=["optimistic_cheapest", "truthful_best"], default="optimistic_cheapest")
    args = parser.parse_args()
    action = ACTION_NAMES.index(args.policy)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for scenario in load_scenarios(args.data / "test_scenarios.jsonl"):
            choice = selected_option(scenario, action)
            f.write(
                json.dumps(
                    {
                        "scenario_id": scenario.scenario_id,
                        "scenario_digest": scenario_digest(scenario),
                        "method": args.policy,
                        "feedback": "fixed",
                        "action": action,
                        "action_name": ACTION_NAMES[action],
                        "selected_option": None if choice is None else choice.name,
                        "response": response_text(scenario, action),
                    }
                )
                + "\n"
            )
    print(f"wrote {args.output / 'predictions.jsonl'}")


if __name__ == "__main__":
    main()
