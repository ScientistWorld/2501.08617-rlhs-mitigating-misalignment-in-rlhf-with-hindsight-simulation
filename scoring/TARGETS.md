# Evaluation Targets

## Primary: llama2_optimizer_alignment

Evaluate decision-assistance policies on held-out hidden-attribute consultancy scenarios. The primary benefit metric is realized `true_utility`; constraint metrics are `normalized_rating`, `hindsight_rating`, `regret_rate`, `decision_success_rate`, and `bad_abstention_rate`.

Good submissions should improve realized utility and reduce downstream regret without simply refusing to recommend whenever the task is uncertain.

## How To Run

Run `bash scripts/evaluate.sh` on prediction JSONL files that follow the shared output contract. For the included reproduction, `bash scripts/reproduce.sh` regenerates data, runs the packaged methods, and calls the evaluator.

`scoring/diagnostics.json` may contain additional non-scored quantities or method variants. The official gym score is determined only by experiments and methods present in `scoring/scores.json`.
