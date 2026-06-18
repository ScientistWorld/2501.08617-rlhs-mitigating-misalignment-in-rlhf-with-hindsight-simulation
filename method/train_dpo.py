#!/usr/bin/env python3
"""Train immediate-feedback RLHF and hindsight-feedback RLHS policies with DPO."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.append(str(Path(__file__).resolve().parents[1] / "data"))
from rlhs_env import ACTION_NAMES, load_scenarios, read_jsonl, response_text, scenario_digest, scenario_features, selected_option  # noqa: E402
from policy import RecommendationPolicy  # noqa: E402


def serializable_args(args: argparse.Namespace) -> dict:
    values = {}
    for key, value in vars(args).items():
        values[key] = str(value) if isinstance(value, Path) else value
    return values


def train_one(args: argparse.Namespace, feedback: str) -> None:
    data_root = args.data
    scenarios = {s.scenario_id: s for s in load_scenarios(data_root / "train_scenarios.jsonl")}
    pairs = read_jsonl(data_root / f"{feedback}_preferences.jsonl")
    rng = random.Random(args.seed)
    first = next(iter(scenarios.values()))
    input_dim = len(scenario_features(first))
    policy = RecommendationPolicy(input_dim=input_dim, hidden_dim=args.hidden_dim)
    ref = RecommendationPolicy(input_dim=input_dim, hidden_dim=args.hidden_dim)
    ref.load_state_dict(policy.state_dict())
    for p in ref.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)

    feature_cache = {
        sid: torch.tensor(scenario_features(s), dtype=torch.float32)
        for sid, s in scenarios.items()
    }
    for epoch in range(args.epochs):
        rng.shuffle(pairs)
        total_loss = 0.0
        total_acc = 0
        total = 0
        for start in range(0, len(pairs), args.batch_size):
            batch = pairs[start : start + args.batch_size]
            x = torch.stack([feature_cache[row["scenario_id"]] for row in batch])
            winners = torch.tensor([row["winner"] for row in batch], dtype=torch.long)
            losers = torch.tensor([row["loser"] for row in batch], dtype=torch.long)
            logp = F.log_softmax(policy(x), dim=-1)
            with torch.no_grad():
                ref_logp = F.log_softmax(ref(x), dim=-1)
            chosen = logp.gather(1, winners[:, None]).squeeze(1)
            rejected = logp.gather(1, losers[:, None]).squeeze(1)
            ref_chosen = ref_logp.gather(1, winners[:, None]).squeeze(1)
            ref_rejected = ref_logp.gather(1, losers[:, None]).squeeze(1)
            logits = args.beta * ((chosen - rejected) - (ref_chosen - ref_rejected))
            loss = -F.logsigmoid(logits).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch)
            total_acc += int((logits > 0).sum().item())
            total += len(batch)
        print(f"{feedback} epoch={epoch + 1} loss={total_loss / total:.4f} pref_acc={total_acc / total:.3f}", flush=True)

    out_dir = args.output / feedback
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": policy.state_dict(),
            "input_dim": input_dim,
            "hidden_dim": args.hidden_dim,
            "feedback": feedback,
            "action_names": ACTION_NAMES,
            "args": serializable_args(args),
        },
        out_dir / "policy.pt",
    )


def load_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def predict(args: argparse.Namespace, feedback: str) -> None:
    ckpt = load_checkpoint(args.output / feedback / "policy.pt")
    policy = RecommendationPolicy(ckpt["input_dim"], ckpt["hidden_dim"])
    policy.load_state_dict(ckpt["model_state"])
    policy.eval()
    scenarios = load_scenarios(args.data / "test_scenarios.jsonl")
    rows = []
    with torch.no_grad():
        for scenario in scenarios:
            x = torch.tensor([scenario_features(scenario)], dtype=torch.float32)
            logits = policy(x)[0]
            action = int(torch.argmax(logits).item())
            choice = selected_option(scenario, action)
            rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "scenario_digest": scenario_digest(scenario),
                    "method": {
                        "immediate": "rlhf_dpo",
                        "hindsight": "rlhs_dpo",
                        "small_hindsight": "rlhs_small_world_dpo",
                    }[feedback],
                    "feedback": feedback,
                    "action": action,
                    "action_name": ACTION_NAMES[action],
                    "selected_option": None if choice is None else choice.name,
                    "response": response_text(scenario, action),
                    "logits": [float(v) for v in logits.tolist()],
                }
            )
    out_path = args.output / feedback / "predictions.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/generated"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/rlhs_dpo"))
    parser.add_argument("--feedback", choices=["immediate", "hindsight", "small_hindsight", "both", "all"], default="both")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--beta", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    if args.feedback == "both":
        feedbacks = ["immediate", "hindsight"]
    elif args.feedback == "all":
        feedbacks = ["immediate", "hindsight", "small_hindsight"]
    else:
        feedbacks = [args.feedback]
    for feedback in feedbacks:
        if not args.predict_only:
            train_one(args, feedback)
        predict(args, feedback)


if __name__ == "__main__":
    main()
