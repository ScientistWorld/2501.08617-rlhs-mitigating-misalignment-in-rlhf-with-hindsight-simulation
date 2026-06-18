# Evaluation Targets

## Primary: llama2_optimizer_alignment

Tests whether the central alignment effect holds in the paper's offline preference-optimization setting on Llama-2-7B.

- **Metric:** true_utility (higher is better)
- **Constraint metric:** normalized_rating (higher is better)
- **How to run evaluation:** Run `bash scripts/reproduce.sh` or `bash scripts/method.sh`, then `bash scripts/evaluate.sh`. The reproduced scores are written as immediate-feedback and partial-hindsight rows for the implemented optimizer variants under this experiment.

## Extension: world_model_ablation

Tests the paper's claim that hindsight simulation remains useful when the downstream outcome is supplied by a smaller, assistant-scale world model rather than the stronger evaluator/world model.

- **Metric:** true_utility (higher is better)
- **Constraint metric:** normalized_rating (higher is better)
- **How to run evaluation:** Run `bash scripts/reproduce.sh`; the evaluator writes DPO immediate-feedback, large-world-hindsight, and small-world-hindsight rows under this experiment.

## Diagnostics

`scoring/diagnostics.json` records additional non-scored quantities from the same run, including hindsight satisfaction, regret rate, truthful decision rate, and sample count. These diagnostics are not included in `scores.json` because the paper's optimizer and world-model ablation tables report normalized rating and true utility.
