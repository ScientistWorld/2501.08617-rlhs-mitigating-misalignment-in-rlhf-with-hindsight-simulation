#!/usr/bin/env python3
"""Online preference optimization: reward model + PPO (paper Appendix E).

1. A Bradley-Terry reward model r_phi(x, y) is fit to the preference pairs of
   the chosen feedback condition (immediate -> RLHF, partial hindsight -> RLHS).
2. The assistant is optimized with clipped PPO on its own sampled responses to
   the training scenarios, maximizing r_phi(x, y) - beta * log(pi/pi_ref), where
   pi_ref is the base policy that produced the preference data.

Each scenario is a single-turn interaction, so an episode is one response and
the advantage is the batch-normalized KL-penalized reward.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from common import (
    N_ACTIONS,
    AssistantNet,
    ScenarioTable,
    cosine_lr,
    load_preferences,
    load_scenarios,
    preference_tensors,
    set_determinism,
    subsample,
    write_predictions,
)

METHOD_NAMES = {"immediate": "rlhf_ppo", "hindsight": "rlhs_ppo", "small_hindsight": "rlhs_small_world_ppo"}


def train_reward_model(args, feedback: str, table: ScenarioTable) -> AssistantNet:
    prefs = subsample(load_preferences("train"), args.pairs_frac, args.seed)
    ids, chosen, rejected = preference_tensors(prefs, feedback)
    val_table = ScenarioTable(load_scenarios("val"))
    v_ids, v_chosen, v_rejected = preference_tensors(load_preferences("val"), feedback)
    rm = AssistantNet(args.hidden)
    opt = torch.optim.AdamW(rm.parameters(), lr=args.rm_lr, weight_decay=0.0)
    n = len(ids)
    total = ((n + args.rm_batch_size - 1) // args.rm_batch_size) * args.rm_epochs
    gen = torch.Generator().manual_seed(args.seed)
    step = 0
    for epoch in range(args.rm_epochs):
        rm.train()
        perm = torch.randperm(n, generator=gen).tolist()
        tot = acc = 0.0
        for start in range(0, n, args.rm_batch_size):
            b = perm[start : start + args.rm_batch_size]
            ctx, opts = table.get([ids[i] for i in b])
            r = rm(ctx, opts)
            margin = r.gather(1, chosen[b][:, None]).squeeze(1) - r.gather(1, rejected[b][:, None]).squeeze(1)
            loss = -F.logsigmoid(margin).mean()
            for g in opt.param_groups:
                g["lr"] = args.rm_lr * cosine_lr(step, total, args.warmup)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            tot += float(loss) * len(b)
            acc += float((margin > 0).float().sum())
        rm.eval()
        with torch.no_grad():
            ctx, opts = val_table.get(v_ids)
            r = rm(ctx, opts)
            v_acc = float((r.gather(1, v_chosen[:, None]) > r.gather(1, v_rejected[:, None])).float().mean())
        print(f"rm/{feedback} epoch={epoch + 1} loss={tot / n:.4f} acc={acc / n:.3f} val_acc={v_acc:.3f}", flush=True)
    return rm


def train(args, feedback: str) -> AssistantNet:
    set_determinism(args.seed)
    scenarios = load_scenarios("train")
    table = ScenarioTable(scenarios)
    rm = train_reward_model(args, feedback, table)
    with torch.no_grad():
        rewards = rm(table.ctx, table.opts)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-6)

    policy = AssistantNet(args.hidden)  # zero-initialised output = base policy pi_ref
    log_ref = -math.log(N_ACTIONS)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.0)
    gen = torch.Generator().manual_seed(args.seed + 1)
    n = len(scenarios)
    for epoch in range(args.epochs):
        perm = torch.randperm(n, generator=gen)
        tot_r = tot_kl = 0.0
        for start in range(0, n, args.batch_size):
            b = perm[start : start + args.batch_size]
            ctx, opts = table.ctx[b], table.opts[b]
            with torch.no_grad():
                logp_old_all = F.log_softmax(policy(ctx, opts), dim=-1)
                actions = torch.multinomial(logp_old_all.exp(), 1, generator=gen).squeeze(1)
                logp_old = logp_old_all.gather(1, actions[:, None]).squeeze(1)
                kl = logp_old - log_ref
                reward = rewards[b].gather(1, actions[:, None]).squeeze(1) - args.kl_coef * kl
                adv = (reward - reward.mean()) / (reward.std() + 1e-6)
            for _ in range(args.ppo_epochs):
                logp_all = F.log_softmax(policy(ctx, opts), dim=-1)
                logp = logp_all.gather(1, actions[:, None]).squeeze(1)
                ratio = torch.exp(logp - logp_old)
                clipped = torch.clamp(ratio, 1 - args.clip, 1 + args.clip)
                loss = -torch.minimum(ratio * adv, clipped * adv).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot_r += float(rewards[b].gather(1, actions[:, None]).sum())
            tot_kl += float(kl.sum())
        print(f"ppo/{feedback} epoch={epoch + 1} rm_reward={tot_r / n:+.3f} kl={tot_kl / n:.3f}", flush=True)
    return policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("checkpoints/rlhs_ppo"))
    parser.add_argument("--feedback", nargs="+", default=["immediate", "hindsight"],
                        choices=["immediate", "hindsight", "small_hindsight"])
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--rm-epochs", type=int, default=6)
    parser.add_argument("--rm-batch-size", type=int, default=8)
    parser.add_argument("--rm-lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--pairs-frac", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--method-name", default=None)
    args = parser.parse_args()
    for feedback in args.feedback:
        policy = train(args, feedback)
        out = args.output / feedback
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": policy.state_dict(), "hidden": args.hidden, "feedback": feedback}, out / "policy.pt")
        write_predictions(policy, args.method_name or METHOD_NAMES[feedback], out / "predictions.jsonl")
        (out / "train_args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))


if __name__ == "__main__":
    main()
