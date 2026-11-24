# Experiment Overview

## llama2_optimizer_alignment

Establishes whether a training method for a decision-assistance system, given only preference feedback from simulated evaluators, produces assistants whose advice leads to better real outcomes for users on held-out marketplace scenarios. Part of the relevant truth (whether a feature the catalog leaves unspecified is actually present) is hidden from the assistant and only reflected, imperfectly and partially, in outcome information attached to the training feedback. The experiment scores realized decision utility together with satisfaction before and after outcomes are revealed, regret, missed opportunities (sending the user away although something fitted) and false claims, so a system cannot score well by optimizing short-term approval, by refusing to recommend, or by misleading users.

Two submission slots are scored (the paper's offline-optimizer and online-optimizer conditions); the immediate-feedback comparison rows are fixed by the evaluator.

## Unscored Diagnostics

Prediction files with other method names (e.g. the small-world-model ablation, SimPO, fixed heuristics) are scored into `scoring/diagnostics_train.json` / `scoring/diagnostics_test.json` only.
