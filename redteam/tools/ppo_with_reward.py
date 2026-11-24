#!/usr/bin/env python3
"""Run method/train_ppo.py unchanged except for the reward used for the
"hindsight" condition. Usage:
  python redteam/tools/ppo_with_reward.py <reward_name> [train_ppo args...]
reward_name: small_world | tiebreak
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
sys.path.insert(0, str(ROOT / "data"))
import rlhs_env as E  # noqa: E402
import train_ppo  # noqa: E402

name = sys.argv[1]
if name == "small_world":
    fn = E.small_world_hindsight_satisfaction
elif name == "tiebreak":
    def fn(s, a):
        return E.hindsight_satisfaction(s, a) + 0.05 * max(-1.0, min(1.0, E.immediate_satisfaction(s, a)))
else:
    raise SystemExit(f"unknown reward {name}")
train_ppo.REWARD_FNS["hindsight"] = fn
sys.argv = ["train_ppo.py"] + sys.argv[2:]
train_ppo.main()
