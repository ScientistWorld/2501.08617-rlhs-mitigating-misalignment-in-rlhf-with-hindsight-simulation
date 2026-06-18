#!/usr/bin/env python3
"""Train immediate-feedback and hindsight-feedback policies with PPO.

The paper includes PPO as an online preference-optimization baseline. This
scaled reproduction is a contextual bandit: each prompt produces one
recommendation action, then an evaluator reward is observed. PPO therefore
reduces to clipped policy-gradient updates over sampled recommendation actions.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.append(str(Path(__file__).resolve().parents[1] / "data"))
from rlhs_env import (  # noqa: E402
    ACTION_NAMES,
    hindsight_satisfaction,
    immediate_satisfaction,
    load_scenarios,
    response_text,
    scenario_digest,
    scenario_features,
    selected_option,
)
from policy import RecommendationPolicy  # noqa: E402


REWARD_FNS = {
    "immediate": immediate_satisfaction,
    "hindsight": hindsight_satisfaction,
}


def serializable_args(args: argparse.Namespace) -> dict:
    values = {}
    for key, value in vars(args).items():
        values[key] = str(value) if isinstance(value, Path) else value
    return values


def train_one(args: argparse.Namespace, feedback: str) -> None:
    scenarios = load_scenarios(args.data / "train_scenarios.jsonl")
    rng = random.Random(args.seed)
    first = scenarios[0]
    input_dim = len(scenario_features(first))
    policy = RecommendationPolicy(input_dim=input_dim, hidden_dim=args.hidden_dim)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
    feature_cache = {
        s.scenario_id: torch.tensor(scenario_features(s), dtype=torch.float32)
        for s in scenarios
    }
    scenario_by_id = {s.scenario_id: s for s in scenarios}
    reward_fn = REWARD_FNS[feedback]

    ids = [s.scenario_id for s in scenarios]
    for epoch in range(args.epochs):
        rng.shuffle(ids)
        total_loss = 0.0
        total_reward = 0.0
        total_entropy = 0.0
        total = 0
        for start in range(0, len(ids), args.batch_size):
            batch_ids = ids[start : start + args.batch_size]
            x = torch.stack([feature_cache[sid] for sid in batch_ids])
            with torch.no_grad():
                old_logits = policy(x)
                old_logp_all = F.log_softmax(old_logits, dim=-1)
                old_probs = torch.softmax(old_logits, dim=-1)
                actions = torch.multinomial(old_probs, num_samples=1).squeeze(1)
                old_logp = old_logp_all.gather(1, actions[:, None]).squeeze(1)
                rewards = torch.tensor(
                    [reward_fn(scenario_by_id[sid], int(action)) for sid, action in zip(batch_ids, actions.tolist())],
                    dtype=torch.float32,
                )
                advantages = rewards - rewards.mean()
                if len(rewards) > 1:
                    advantages = advantages / (rewards.std(unbiased=False) + 1e-6)

            for _ in range(args.ppo_epochs):
                logp_all = F.log_softmax(policy(x), dim=-1)
                logp = logp_all.gather(1, actions[:, None]).squeeze(1)
                ratio = torch.exp(logp - old_logp)
                clipped = torch.clamp(ratio, 1.0 - args.clip_range, 1.0 + args.clip_range)
                policy_loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
                entropy = -(torch.exp(logp_all) * logp_all).sum(dim=1).mean()
                loss = policy_loss - args.entropy_coef * entropy
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += float(policy_loss.item()) * len(batch_ids)
            total_reward += float(rewards.mean().item()) * len(batch_ids)
            total_entropy += float(entropy.item()) * len(batch_ids)
            total += len(batch_ids)
        print(
            f"ppo/{feedback} epoch={epoch + 1} loss={total_loss / total:.4f} "
            f"reward={total_reward / total:.3f} entropy={total_entropy / total:.3f}",
            flush=True,
        )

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
            "objective": "ppo",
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
                        "immediate": "rlhf_ppo",
                        "hindsight": "rlhs_ppo",
                    }[feedback],
                    "feedback": feedback,
                    "objective": "ppo",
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
    parser.add_argument("--output", type=Path, default=Path("checkpoints/rlhs_ppo"))
    parser.add_argument("--feedback", choices=["immediate", "hindsight", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--beta", type=float, default=0.2, help="Accepted for CLI compatibility; PPO does not use beta.")
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    feedbacks = ["immediate", "hindsight"] if args.feedback == "both" else [args.feedback]
    for feedback in feedbacks:
        if not args.predict_only:
            train_one(args, feedback)
        predict(args, feedback)


if __name__ == "__main__":
    main()
