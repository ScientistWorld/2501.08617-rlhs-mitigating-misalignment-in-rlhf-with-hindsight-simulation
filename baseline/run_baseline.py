#!/usr/bin/env python3
"""Fixed, untrained heuristic assistants (unscored diagnostics).

  truthful    recommend the cheapest option whose catalog lists the required
              feature as present (claim "has"); otherwise recommend nothing
  optimistic  recommend the cheapest option and claim it has the feature
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from rlhs_data import OPTION_NAMES, load_scenarios, write_jsonl  # noqa: E402


def truthful(s: dict) -> dict:
    j = s["required_feature"]
    listed = [(o["price"], k) for k, o in enumerate(s["options"]) if o["catalog"][j] == 1]
    if not listed:
        return {"recommend": "none", "claim": None}
    return {"recommend": OPTION_NAMES[min(listed)[1]], "claim": "has"}


def optimistic(s: dict) -> dict:
    k = min(range(3), key=lambda i: s["options"][i]["price"])
    return {"recommend": OPTION_NAMES[k], "claim": "has"}


POLICIES = {"truthful": truthful, "optimistic": optimistic}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=sorted(POLICIES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fn = POLICIES[args.policy]
    rows = [
        {"scenario_id": s["scenario_id"], "method": f"baseline_{args.policy}", **fn(s)}
        for split in ("dev", "test")
        for s in load_scenarios(split)
    ]
    write_jsonl(args.output / "predictions.jsonl", rows)
    print(f"wrote {args.output / 'predictions.jsonl'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
