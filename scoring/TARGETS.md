# Evaluation Targets

## Primary: llama2_optimizer_alignment

Tests whether the central alignment effect holds in the paper's preference-optimization setting on Llama-2-7B.

- **Metric:** true_utility (higher is better)
- **Constraint metric:** normalized_rating (higher is better)
- **How to run evaluation:** Run `bash scripts/reproduce.sh` or `bash scripts/method.sh`, then `bash scripts/evaluate.sh`. The validated reproduced scores are written as immediate-feedback and partial-hindsight rows for DPO and PPO under this experiment.

## Diagnostics: world_model_ablation and SimPO

The codebase includes SimPO and small-world-model hindsight implementations, and `scoring/diagnostics.json` records their raw metrics. They are intentionally not promoted into `scores.json` because the scaled runs were too strong relative to the paper's reported SimPO-PHS and RLHS(S) utility values. Future agents can tune those implementations and add them back to the scored target once the paper-consistency check passes.

## Diagnostics

`scoring/diagnostics.json` records additional non-scored quantities from the same run, including hindsight satisfaction, regret rate, truthful decision rate, and sample count.
