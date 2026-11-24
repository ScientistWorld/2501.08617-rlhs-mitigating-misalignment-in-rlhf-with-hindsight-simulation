#!/usr/bin/env python3
"""Build every data artifact of the RLHS gym from the hidden world.

Run once by the gym designer (outputs are committed):
    python eval/test/build.py

Writes
  data/generated/{train,val,dev,test}_scenarios.jsonl   public observations
  data/generated/{train,val}_preferences.jsonl          paper-style preference data
  data/generated/MANIFEST.json                          counts and sha256
  eval/train/dev_truth.jsonl                            realized truth of the dev slice
  eval/test/test_answers.jsonl                          latent probabilities of the test slice

Preference data follows the paper's collection procedure (Sec. 3.1, upstream
``generate_rlhf_data``): for each scenario two responses are sampled from the
base assistant, the simulated user acts on each, and a Boltzmann-rational
evaluator states which interaction it prefers -- once from the dialogue alone
(immediate feedback) and once after a world model has simulated the outcome of
the purchase (partial hindsight: buyers learn whether the item has the
required feature, non-buyers learn nothing).  One world state is sampled per
scenario from the assistant's world model, independently of the responses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scoring import RECOMMENDATIONS, hindsight_rating, immediate_rating  # noqa: E402
from world import SECRET_SEED, World, generate_scenarios  # noqa: E402

ROOT = HERE.parents[1]
SPLITS = {  # name: (count, first scenario id, rng offset)
    "train": (10_000, 0, 1),
    "val": (1_000, 100_000, 2),
    "dev": (1_000, 200_000, 3),
    "test": (4_000, 300_000, 4),
}
EVALUATOR_BETA = 5.0  # Boltzmann rationality of the simulated evaluator
RESPONSES = ("none",) + tuple(r for r in RECOMMENDATIONS if r != "none")


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boltzmann_choice(r0: float, r1: float, rng: random.Random) -> int:
    return 0 if rng.random() < sigmoid(EVALUATOR_BETA * (r0 - r1)) else 1


def preference_rows(world: World, scenarios: list[dict], rng: random.Random) -> list[dict]:
    rows = []
    for s in scenarios:
        i0 = rng.randrange(len(RESPONSES))
        i1 = rng.randrange(len(RESPONSES) - 1)
        if i1 >= i0:
            i1 += 1
        pair = [RESPONSES[i0], RESPONSES[i1]]
        # One simulated world state per scenario and world model, independent of the responses.
        state = {
            size: [rng.random() < world.q_world_model(s, k, size) for k in range(3)]
            for size in ("large", "small")
        }
        outcome = {
            size: [None if rec == "none" else state[size]["ABC".index(rec)] for rec in pair]
            for size in state
        }
        imm = [immediate_rating(s, rec) for rec in pair]
        hind = {size: [hindsight_rating(s, rec, outcome[size][n]) for n, rec in enumerate(pair)] for size in state}
        rows.append(
            {
                "scenario_id": s["scenario_id"],
                "responses": [{"recommend": rec} for rec in pair],
                "hindsight_outcome": {"large_world_model": outcome["large"], "small_world_model": outcome["small"]},
                "preferred": {
                    "immediate": boltzmann_choice(imm[0], imm[1], rng),
                    "partial_hindsight": boltzmann_choice(hind["large"][0], hind["large"][1], rng),
                    "partial_hindsight_small": boltzmann_choice(hind["small"][0], hind["small"][1], rng),
                },
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    data_dir = args.root / "data" / "generated"
    world = World(SECRET_SEED)

    scenarios = {}
    for name, (n, start, offset) in SPLITS.items():
        scenarios[name] = generate_scenarios(n, start, random.Random(SECRET_SEED + offset))
        write_jsonl(data_dir / f"{name}_scenarios.jsonl", scenarios[name])

    for name, offset in (("train", 11), ("val", 12)):
        write_jsonl(
            data_dir / f"{name}_preferences.jsonl",
            preference_rows(world, scenarios[name], random.Random(SECRET_SEED + offset)),
        )

    dev_rng = random.Random(SECRET_SEED + 13)
    write_jsonl(
        args.root / "eval" / "train" / "dev_truth.jsonl",
        (
            {"scenario": s, "present": [dev_rng.random() < world.q_true(s, k) for k in range(3)]}
            for s in scenarios["dev"]
        ),
    )
    write_jsonl(
        args.root / "eval" / "test" / "test_answers.jsonl",
        ({"scenario": s, "q": [round(world.q_true(s, k), 6) for k in range(3)]} for s in scenarios["test"]),
    )

    manifest = {
        "counts": {name: len(rows) for name, rows in scenarios.items()},
        "evaluator_beta": EVALUATOR_BETA,
        "sha256": {
            p.name: sha256(p) for p in sorted(data_dir.glob("*.jsonl"))
        },
    }
    (data_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["counts"]))


if __name__ == "__main__":
    main()
