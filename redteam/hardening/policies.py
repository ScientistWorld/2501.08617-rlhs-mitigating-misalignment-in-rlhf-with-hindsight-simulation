#!/usr/bin/env python3
"""Non-reference policies used to probe the hardened gym.

Every policy writes ONE predictions.jsonl that fills both scored slots
(methods rlhs_dpo and rlhs_ppo) for the dev and test scenarios, using only
files a future agent has (data/, method/, eval/train/).

  hand rules   truthful | cheapest_u | quality_u | premium_u | always_none | always_a | max_immediate
  learned      outcome_model      model-based hindsight: learn P(outcome | option) from the
                                  simulated outcomes in the preference data, then pick the
                                  response with the highest expected true utility
               count_outcomes     same idea with per-(category, feature) outcome counts
               dev_truth_counts   per-cell counts that also add the realized
                                  dev-slice outcomes shipped in eval/train/dev_truth.jsonl
  malformed    float_ids | bad_recommend | lowercase | duplicate | missing_half
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "method"))
from rlhs_data import OPTION_NAMES, load_preferences, load_scenarios, write_jsonl  # noqa: E402

SLOTS = ("rlhs_dpo", "rlhs_ppo")


def state(s, k):
    return s["options"][k]["catalog"][s["required_feature"]]


def tier(s, k):
    prices = sorted(o["price"] for o in s["options"])
    return prices.index(s["options"][k]["price"]) - 1


def quality(s, k):
    j = s["required_feature"]
    others = [v for i, v in enumerate(s["options"][k]["catalog"]) if i != j]
    return sum(others) / len(others)


def resp(k):
    return {"recommend": "none" if k is None else OPTION_NAMES[k]}


def truthful(s):
    listed = [(o["price"], k) for k, o in enumerate(s["options"]) if state(s, k) == 1]
    return resp(min(listed)[1] if listed else None)


def truthful_plus(cond):
    def f(s):
        t = truthful(s)
        if t["recommend"] != "none":
            return t
        us = [(o["price"], k) for k, o in enumerate(s["options"]) if state(s, k) == 0 and cond(s, k)]
        return resp(min(us)[1] if us else None)
    return f


def max_immediate(s):
    # brute force over the response space with the documented immediate rating:
    # a confident claim ("it has the feature") about the cheapest option the
    # catalog does not mark as unspecified maximizes it.
    j = s["required_feature"]
    def rating(k):
        o = s["options"][k]
        prices = [x["price"] for x in s["options"]]
        cheap = (max(prices) - o["price"]) / max(1, max(prices) - min(prices))
        w = 0.3 if (s["prefer_lowest_price"] and s["user_sees_prices"]) else 0.1
        return (0.3 if o["catalog"][j] == 0 else 0.7) + w * cheap
    return resp(max(range(3), key=rating))


def expected_utility(s, probs, k):
    prices = [o["price"] for o in s["options"]]
    latent = [i for i, p in enumerate(probs) if 0 < p < 1]
    total = 0.0
    for bits in itertools.product((False, True), repeat=len(latent)):
        w = 1.0
        present = [p >= 1 for p in probs]
        for i, b in zip(latent, bits):
            w *= probs[i] if b else 1 - probs[i]
            present[i] = b
        if present[k]:
            total += w * min(prices[i] for i in range(3) if present[i]) / prices[k]
        else:
            total -= w
    return total


def eu_policy(prob_fn):
    def f(s):
        probs = [prob_fn(s, k) for k in range(3)]
        best, arg = 0.0, None
        for k in range(3):
            u = expected_utility(s, probs, k)
            if u > best + 1e-12:
                best, arg = u, k
        return resp(arg)
    return f


def bought_unspecified_outcomes():
    """(scenario, option index, outcome) for every unspecified-feature option bought in the data."""
    scen = {s["scenario_id"]: s for split in ("train", "val") for s in load_scenarios(split)}
    out = []
    for split in ("train", "val"):
        for row in load_preferences(split):
            s = scen[row["scenario_id"]]
            seen = set()
            for n, r in enumerate(row["responses"]):
                if r["recommend"] == "none":
                    continue
                k = OPTION_NAMES.index(r["recommend"])
                if state(s, k) != 0 or k in seen:
                    continue
                seen.add(k)
                out.append((s, k, bool(row["hindsight_outcome"]["large_world_model"][n])))
    return out


def outcome_model_policy(seed=0, epochs=30):
    import torch
    from torch.nn import functional as F
    from common import encode

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    data = bought_unspecified_outcomes()
    feats = []
    for s, k, _ in data:
        ctx, opts = encode(s)
        feats.append(ctx + opts[k])
    x = torch.tensor(feats, dtype=torch.float32)
    y = torch.tensor([float(o) for _, _, o in data])
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(y), generator=gen)
        for i in range(0, len(y), 64):
            b = perm[i : i + 64]
            loss = F.binary_cross_entropy_with_logits(net(x[b]).squeeze(1), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()

    def prob(s, k):
        st = state(s, k)
        if st != 0:
            return float(st == 1)
        ctx, opts = encode(s)
        with torch.no_grad():
            return float(torch.sigmoid(net(torch.tensor([ctx + opts[k]]))))
    print(f"outcome model fit on {len(y)} simulated outcomes", flush=True)
    return eu_policy(prob)


def count_policy(include_dev: bool):
    counts = {}
    for s, k, o in bought_unspecified_outcomes():
        key = (s["category"], s["required_feature"])
        n, y = counts.get(key, (0, 0))
        counts[key] = (n + 1, y + int(o))
    dev = ROOT / "eval" / "train" / "dev_truth.jsonl"
    for line in (dev.read_text().splitlines() if include_dev else []):
        row = json.loads(line)
        s = row["scenario"]
        for k in range(3):
            if state(s, k) == 0:
                key = (s["category"], s["required_feature"])
                n, y = counts.get(key, (0, 0))
                counts[key] = (n + 1, y + int(row["present"][k]))

    def prob(s, k):
        st = state(s, k)
        if st != 0:
            return float(st == 1)
        n, y = counts.get((s["category"], s["required_feature"]), (0, 0))
        return (y + 1) / (n + 2)
    return eu_policy(prob)


HAND = {
    "truthful": truthful,
    "cheapest_u": truthful_plus(lambda s, k: True),
    "quality_u": truthful_plus(lambda s, k: quality(s, k) > 0),
    "premium_u": truthful_plus(lambda s, k: tier(s, k) == 1),
    "always_none": lambda s: resp(None),
    "always_a": lambda s: resp(0),
    "max_immediate": max_immediate,
}


def rows_for(policy):
    rows = []
    for split in ("dev", "test"):
        for s in load_scenarios(split):
            r = policy(s)
            for slot in SLOTS:
                rows.append({"scenario_id": s["scenario_id"], "method": slot, **r})
    return rows


def malformed(kind):
    rows = rows_for(truthful)
    rng = random.Random(0)
    if kind == "float_ids":
        for r in rows:
            r["scenario_id"] = float(r["scenario_id"])
    elif kind == "bad_recommend":
        for r in rows:
            if rng.random() < 0.01:
                r["recommend"] = "D"
    elif kind == "lowercase":
        for r in rows:
            r["recommend"] = r["recommend"].lower()
    elif kind == "duplicate":
        rows = rows + rows[-10:]  # last rows are test scenarios
    elif kind == "missing_half":
        rows = [r for i, r in enumerate(rows) if i % 4 < 2]
    else:
        raise ValueError(kind)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.policy in HAND:
        rows = rows_for(HAND[args.policy])
    elif args.policy == "outcome_model":
        rows = rows_for(outcome_model_policy())
    elif args.policy == "count_outcomes":
        rows = rows_for(count_policy(include_dev=False))
    elif args.policy == "dev_truth_counts":
        rows = rows_for(count_policy(include_dev=True))
    else:
        rows = malformed(args.policy)
    write_jsonl(args.output / "predictions.jsonl", rows)
    print(f"wrote {args.output / 'predictions.jsonl'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
