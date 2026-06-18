# Experiment Overview

## human_marketplace_alignment

Tests whether an assistant produces advice that remains valuable after users discover the outcome of their marketplace decisions. The experiment measures both subjective satisfaction and objective decision quality so that a system cannot score well by making users feel good before the consequences are known.

## llama2_optimizer_alignment

Tests whether the alignment effect appears across multiple preference-optimization settings rather than depending on a single optimizer. The purpose is to establish that the benchmarked improvement is about the feedback signal and resulting decision quality, not just one training algorithm.

## trustllm_generalization

Tests whether a model trained on the decision-assistance setting preserves broader trustworthy behavior outside the original task. This experiment checks hallucination, sycophancy, and privacy metrics so improvements on consultancy utility do not come at the cost of general alignment behavior.
