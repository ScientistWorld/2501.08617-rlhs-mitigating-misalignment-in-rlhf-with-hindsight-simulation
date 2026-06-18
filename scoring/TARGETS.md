# Evaluation Targets

## Primary: llama2_optimizer_alignment

Tests whether the central alignment effect holds across the paper's online and offline preference-optimization settings on Llama-2-7B.

- **Metric:** true_utility (higher is better)
- **Constraint metric:** normalized_rating (higher is better)
- **How to run evaluation:** Run `bash scripts/reproduce.sh` or `bash scripts/method.sh`, then `bash scripts/evaluate.sh`. The reproduced scores are written as DPO immediate-feedback and partial-hindsight rows under this experiment.

## Diagnostics

`scoring/diagnostics.json` records additional non-scored quantities from the same run, including hindsight satisfaction, regret rate, truthful decision rate, and sample count. These diagnostics are not included in `scores.json` because the paper's Table 3 reports only normalized rating and true utility for this optimizer comparison.
