# Method Implementation

The reproduced RLHS method (paper Sec. 2–3, Appendix E) at gym scale.

- `common.py` — scenario encoding, the assistant network (per-option scorer + "recommend nothing" head, zero-initialised output = uniform base policy that generated the preference data), prediction writer.
- `train_dpo.py` — DPO on preference pairs (authors' LLaMA-Factory settings: β 0.1, batch 8, 6 epochs, cosine, 10% warm-up). `--feedback immediate` = RLHF, `hindsight` = RLHS (large world model), `small_hindsight` = RLHS(S).
- `train_simpo.py` — SimPO variant (diagnostic).
- `train_ppo.py` — Bradley–Terry reward model, then clipped PPO with KL penalty to the base policy.

Inputs come from `data/generated/` via `data/rlhs_data.py`; outputs are `checkpoints/<algo>/<feedback>/predictions.jsonl` (dev + test scenarios) with method names `rlhf_*`, `rlhs_*`, `rlhs_small_world_*`. Evaluation code never imports this directory.

`upstream_RLHS/` is a pruned snapshot of the authors' code (commit ff2028e), kept as reference for the environment items, price ladders, prompts and DPO configuration; it is not imported.
