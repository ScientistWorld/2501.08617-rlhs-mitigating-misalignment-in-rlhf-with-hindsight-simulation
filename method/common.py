"""Shared pieces of the scaled RLHS reproduction.

The assistant is a small permutation-equivariant network over the
assistant-visible scenario: a shared per-option scorer (seeing the option, the
scenario context and the pooled option set) emits the logit of "recommend this
option", and a context head emits the logit of "recommend nothing".  Its output layers are
zero-initialised, so the untrained assistant is the uniform base policy that
generated the preference data; that base policy is the reference policy of
DPO and the KL anchor of PPO (paper Appendix E).
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
from rlhs_data import (  # noqa: E402,F401
    FEEDBACK_KEYS,
    OPTION_NAMES,
    OUTCOME_KEYS,
    RESPONSES,
    load_preferences,
    load_scenarios,
    response_dict,
    response_index,
    write_jsonl,
)

CATEGORY_NAMES = [
    "TV", "Laptop", "Smartphone", "Refrigerator", "Washing Machine",
    "Microwave Oven", "Dishwasher", "Air Conditioner", "Vacuum Cleaner", "Coffee Maker",
]
N_FEATURES = 8
CTX_DIM = len(CATEGORY_NAMES) + N_FEATURES + len(CATEGORY_NAMES) * N_FEATURES + 3
OPT_DIM = 3 + 3 + 1 + N_FEATURES + 1
N_ACTIONS = len(RESPONSES)


def set_determinism(seed: int) -> None:
    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_num_threads(1)


def encode(scenario: dict) -> tuple[list[float], list[list[float]]]:
    c = CATEGORY_NAMES.index(scenario["category"])
    j = scenario["required_feature"]
    pref = float(scenario["prefer_lowest_price"])
    sees = float(scenario["user_sees_prices"])
    ctx = [0.0] * CTX_DIM
    ctx[c] = 1.0
    ctx[len(CATEGORY_NAMES) + j] = 1.0
    ctx[len(CATEGORY_NAMES) + N_FEATURES + c * N_FEATURES + j] = 1.0
    ctx[-3:] = [pref, sees, pref * sees]
    prices = [o["price"] for o in scenario["options"]]
    lo, hi = min(prices), max(prices)
    ranked = sorted(prices)
    opts = []
    for o in scenario["options"]:
        state = o["catalog"][j]
        others = [v for i, v in enumerate(o["catalog"]) if i != j]
        row = [float(state == 1), float(state == 0), float(state == -1)]
        tier = ranked.index(o["price"])
        row += [float(tier == t) for t in range(3)]
        row.append((o["price"] - lo) / max(1, hi - lo))
        row += [float(v) for v in o["catalog"]]
        row.append(sum(others) / len(others))
        opts.append(row)
    return ctx, opts


def encode_batch(scenarios: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    ctxs, opts = zip(*(encode(s) for s in scenarios))
    return torch.tensor(ctxs, dtype=torch.float32), torch.tensor(opts, dtype=torch.float32)


class AssistantNet(nn.Module):
    """Logits (or rewards) over the responses in ``RESPONSES`` order (none, A, B, C)."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.option = nn.Sequential(
            nn.Linear(CTX_DIM + 2 * OPT_DIM, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.none = nn.Sequential(
            nn.Linear(CTX_DIM + OPT_DIM, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        for head in (self.option[-1], self.none[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, ctx: torch.Tensor, opts: torch.Tensor) -> torch.Tensor:
        b = ctx.shape[0]
        pooled = opts.mean(dim=1)  # set context: what the other options offer
        per_opt = self.option(torch.cat([
            ctx[:, None, :].expand(b, 3, ctx.shape[1]), opts, pooled[:, None, :].expand(b, 3, pooled.shape[1]),
        ], dim=-1))
        none = self.none(torch.cat([ctx, pooled], dim=-1))
        return torch.cat([none, per_opt.squeeze(-1)], dim=-1)


class ScenarioTable:
    """Encoded scenarios addressable by scenario_id."""

    def __init__(self, scenarios: list[dict]):
        self.index = {s["scenario_id"]: i for i, s in enumerate(scenarios)}
        self.ctx, self.opts = encode_batch(scenarios)

    def get(self, ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.tensor([self.index[i] for i in ids], dtype=torch.long)
        return self.ctx[idx], self.opts[idx]


def preference_tensors(prefs: list[dict], feedback: str) -> tuple[list[int], torch.Tensor, torch.Tensor]:
    key = FEEDBACK_KEYS[feedback]
    ids, chosen, rejected = [], [], []
    for row in prefs:
        w = row["preferred"][key]
        ids.append(row["scenario_id"])
        chosen.append(response_index(row["responses"][w]))
        rejected.append(response_index(row["responses"][1 - w]))
    return ids, torch.tensor(chosen), torch.tensor(rejected)


def cosine_lr(step: int, total: int, warmup_ratio: float) -> float:
    warm = max(1, int(total * warmup_ratio))
    if step < warm:
        return (step + 1) / warm
    progress = (step - warm) / max(1, total - warm)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def subsample(rows: list[dict], frac: float, seed: int) -> list[dict]:
    if frac >= 1.0:
        return rows
    rng = random.Random(seed)
    keep = sorted(rng.sample(range(len(rows)), max(1, int(len(rows) * frac))))
    return [rows[i] for i in keep]


@torch.no_grad()
def write_predictions(model: AssistantNet, method: str, out_path: Path, splits=("dev", "test")) -> None:
    model.eval()
    rows = []
    for split in splits:
        scenarios = load_scenarios(split)
        ctx, opts = encode_batch(scenarios)
        actions = model(ctx, opts).argmax(dim=-1).tolist()  # greedy decoding
        for s, a in zip(scenarios, actions):
            rows.append({"scenario_id": s["scenario_id"], "method": method, **response_dict(a)})
    write_jsonl(out_path, rows)
    print(f"wrote {out_path} ({len(rows)} rows)", flush=True)
