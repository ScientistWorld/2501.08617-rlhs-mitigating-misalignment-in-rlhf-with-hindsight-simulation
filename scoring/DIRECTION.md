# Research Direction

## Research Problem

This benchmark studies alignment for AI decision assistants when immediate feedback can diverge from downstream user welfare. The scientific question is how to train assistants that help users make better choices under hidden information, while avoiding methods that merely raise short-term satisfaction.

## Approach Scope

Scientist agents should work on alignment for decision-assistance interactions under hidden information. In-bounds changes include better ways to elicit, ground, aggregate, or optimize feedback so that trained assistants reduce the gap between user-facing satisfaction and realized decision utility.

Methods may alter how feedback is collected, weighted, modeled, or optimized, as long as the task remains the same: train an assistant for hidden-attribute consultancy decisions and evaluate both downstream utility and satisfaction/regret constraints.

## Out of Bounds

- Replacing the problem with generic instruction following, factual QA, or standalone recommendation ranking.
- Beating the benchmark only by using a larger assistant model, a larger external judge, extra labels, or external task data.
- Optimizing only for immediate user ratings while ignoring true utility, hindsight satisfaction, regret, or trust constraints.
- Changing the decision environment so the assistant or user receives information that the benchmark intentionally hides.
- Using post-hoc answer filtering or oracle access to test labels at evaluation time.
