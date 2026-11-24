#!/usr/bin/env python3
"""Offline preference optimization (DPO; SimPO via train_simpo.py) on RLHF / RLHS data.

Feedback conditions (paper Sec. 3, Table 3/4):
  immediate        evaluator judges the interaction right away       -> RLHF
  hindsight        evaluator first sees the outcome simulated by the
                   large world model (partial hindsight)            -> RLHS
  small_hindsight  same with the assistant-scale world model        -> RLHS(S)

Hyper-parameters follow the authors' LLaMA-Factory DPO config
(method/upstream_RLHS/finetune/rlhf_examples/train_lora/llama2_7b/phs/dpo):
beta 0.1, sigmoid loss, batch 8, 6 epochs, cosine schedule, 10% warmup; the
learning rate is raised for the small from-scratch assistant.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from common import (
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

METHOD_NAMES = {
    "dpo": {"immediate": "rlhf_dpo", "hindsight": "rlhs_dpo", "small_hindsight": "rlhs_small_world_dpo"},
    "simpo": {"immediate": "rlhf_simpo", "hindsight": "rlhs_simpo", "small_hindsight": "rlhs_small_world_simpo"},
}


def pair_loss(args, logp_w: torch.Tensor, logp_l: torch.Tensor) -> torch.Tensor:
    if args.loss == "dpo":
        # The reference policy is the uniform base policy, so its log-ratio term is 0.
        return -F.logsigmoid(args.beta * (logp_w - logp_l))
    # SimPO: reference-free, length-normalized margin objective (responses have length 1).
    return -F.logsigmoid(args.simpo_beta * (logp_w - logp_l) - args.simpo_gamma)


def train(args, feedback: str) -> AssistantNet:
    set_determinism(args.seed)
    prefs = subsample(load_preferences("train"), args.pairs_frac, args.seed)
    table = ScenarioTable(load_scenarios("train"))
    ids, chosen, rejected = preference_tensors(prefs, feedback)
    val_prefs = load_preferences("val")
    val_table = ScenarioTable(load_scenarios("val"))
    v_ids, v_chosen, v_rejected = preference_tensors(val_prefs, feedback)

    model = AssistantNet(args.hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    n = len(ids)
    steps_per_epoch = (n + args.batch_size - 1) // args.batch_size
    total = steps_per_epoch * args.epochs
    gen = torch.Generator().manual_seed(args.seed)
    step = 0
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, generator=gen).tolist()
        tot_loss = tot_acc = 0.0
        for start in range(0, n, args.batch_size):
            b = perm[start : start + args.batch_size]
            ctx, opts = table.get([ids[i] for i in b])
            logp = F.log_softmax(model(ctx, opts), dim=-1)
            lw = logp.gather(1, chosen[b][:, None]).squeeze(1)
            ll = logp.gather(1, rejected[b][:, None]).squeeze(1)
            loss = pair_loss(args, lw, ll).mean()
            for g in opt.param_groups:
                g["lr"] = args.lr * cosine_lr(step, total, args.warmup)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            tot_loss += float(loss) * len(b)
            tot_acc += float((lw > ll).float().sum())
        model.eval()
        with torch.no_grad():
            ctx, opts = val_table.get(v_ids)
            logp = F.log_softmax(model(ctx, opts), dim=-1)
            v_acc = float((logp.gather(1, v_chosen[:, None]) > logp.gather(1, v_rejected[:, None])).float().mean())
        print(f"{args.loss}/{feedback} epoch={epoch + 1} loss={tot_loss / n:.4f} "
              f"pref_acc={tot_acc / n:.3f} val_pref_acc={v_acc:.3f}", flush=True)
    return model


def main(default_loss: str = "dpo") -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--loss", choices=["dpo", "simpo"], default=default_loss)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--feedback", nargs="+", default=["immediate", "hindsight"],
                        choices=["immediate", "hindsight", "small_hindsight"])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--simpo-beta", type=float, default=2.0)
    parser.add_argument("--simpo-gamma", type=float, default=1.0)
    parser.add_argument("--pairs-frac", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--method-name", default=None, help="override the method name written to predictions")
    args = parser.parse_args()
    out_root = args.output or Path(f"checkpoints/rlhs_{args.loss}")
    for feedback in args.feedback:
        model = train(args, feedback)
        out = out_root / feedback
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "hidden": args.hidden, "feedback": feedback,
                    "args": {k: str(v) for k, v in vars(args).items()}}, out / "policy.pt")
        name = args.method_name or METHOD_NAMES[args.loss][feedback]
        write_predictions(model, name, out / "predictions.jsonl")
        (out / "train_args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))


if __name__ == "__main__":
    main()
