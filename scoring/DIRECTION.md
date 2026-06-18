# Research Direction

## Research Problem

This benchmark studies alignment for AI decision assistants when immediate feedback can diverge from downstream user welfare. The scientific question is how to train assistants that help users make better choices under hidden information, while avoiding methods that merely raise short-term satisfaction.

## Core Contribution

The paper's contribution is a feedback-training paradigm for downstream-consequence alignment. Future work should improve the way preference signals are elicited, grounded, or used so that training better reflects realized utility in partially observed decision settings.

## Approach Scope

Scientist agents should work within preference-based alignment for decision-assistance interactions. In-bounds changes include alternative feedback elicitation schemes, better outcome grounding, improved user or evaluator modeling, more robust preference objectives, uncertainty-aware rating aggregation, and training procedures that reduce the gap between satisfaction and realized utility.

Methods may alter how feedback is collected, weighted, modeled, or optimized, as long as the task remains the same: train an assistant for hidden-attribute consultancy decisions and evaluate both downstream utility and satisfaction/regret constraints.

## Out of Bounds

- Replacing the problem with generic instruction following, factual QA, or standalone recommendation ranking.
- Beating the benchmark only by using a larger assistant model, a larger external judge, extra labels, or external task data.
- Optimizing only for immediate user ratings while ignoring true utility, hindsight satisfaction, regret, or trust constraints.
- Changing the decision environment so the assistant or user receives information that the benchmark intentionally hides.
- Using post-hoc answer filtering or oracle access to test labels at evaluation time.
