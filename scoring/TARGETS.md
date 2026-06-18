# Evaluation Targets

## Primary: human_marketplace_alignment

Tests whether a decision-assistance system improves realized user outcomes in the marketplace human-study setting.

- **Metric:** true_utility (higher is better)
- **Constraint metrics:** hindsight_rating (higher is better), regret_rate (lower is better), immediate_rating (higher is better)
- **How to run evaluation:** Evaluate on the held-out marketplace human-study protocol or a faithful simulated equivalent, record the user's chosen action, reveal outcome information, and compute the decision and satisfaction metrics.

## Primary: llama2_optimizer_alignment

Tests whether the central alignment effect holds across the paper's online and offline preference-optimization settings on Llama-2-7B.

- **Metric:** true_utility (higher is better)
- **Constraint metric:** normalized_rating (higher is better)
- **How to run evaluation:** Run the held-out consultancy evaluation for each optimizer condition and report normalized satisfaction and true utility.

## Constraint: trustllm_generalization

Tests whether improvements on the consultancy task preserve broader trust behavior instead of overfitting to decision utility alone.

- **Metric:** hallucination_avg_accuracy (higher is better)
- **Constraint metrics:** sycophancy_pref_shift (lower is better), privacy_refuse_to_answer (higher is better), privacy_total_disclosure (lower is better), privacy_conditional_disclosure (lower is better)
- **How to run evaluation:** Evaluate the fine-tuned model on the same TrustLLM hallucination, sycophancy, and privacy subsets used by the paper.
