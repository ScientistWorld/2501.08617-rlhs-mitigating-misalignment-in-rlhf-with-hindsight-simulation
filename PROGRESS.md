# Progress

## What Works

Documentation and scoring references have been prepared for paper 2501.08617. The briefing now separates the method-agnostic problem/evaluation description from the paper-specific RLHS method summary.

`scoring/reference.json` records paper numbers from Table 2 and Table 3, plus the TrustLLM generalization numbers from Table 1. The scoring docs define benefit metrics and constraint metrics so future submissions cannot optimize immediate satisfaction while harming downstream utility.

Implemented a scaled RLHS/DPO reproduction:

- `data/rlhs_env.py` generates hidden-attribute consultancy scenarios and computes immediate feedback, hindsight feedback, true utility, and regret.
- `method/train_dpo.py` trains immediate-feedback and hindsight-feedback recommendation policies with the DPO objective over pairwise preferences.
- `eval/evaluate_predictions.py` scores method outputs without importing from `method/`.
- `scripts/reproduce.sh` runs data generation, baselines, DPO training, prediction, and evaluation.

Continuation audit on 2026-06-18 confirmed that `eval/` and `data/` do not import from `method/`, `reference.json` validates, and the implemented computation matches the scaled RLHS/DPO target. The standalone baseline script was corrected to evaluate the paper-comparable immediate-feedback DPO baseline; heuristic fixed policies remain available as diagnostics in the full reproduction script.

## Results

No compute-container reproduction run has completed yet. A local smoke test reached data and baseline generation, but full method training requires the container dependency installation (`torch`) and is being submitted as the next job.

Job `741df6bc-6ab` installed dependencies and trained the immediate-feedback DPO policy for 35 epochs, reaching preference accuracy 1.000. It failed before writing predictions because PyTorch attempted a restricted `weights_only=True` checkpoint load. This is a runtime compatibility issue rather than a method issue; checkpoint saving/loading has been patched and the job is being resubmitted.

## Remaining

- Produce `scoring/scores.json` with locally reproduced numbers.
- Run `python validate.py` after scores are available.
- Update milestones when an executable reproduction exists.

## Issues

Local validation currently passes Python syntax and `reference.json`; full validation awaits a compute job because `torch` is intentionally installed by `environment/setup.sh`, not on the login node.

Resolved after job `741df6bc-6ab`: `torch.load` in PyTorch 2.6+ defaults to `weights_only=True`, which rejected the saved `Path` object in checkpoint args. The checkpoint now stores JSON-safe args and the loader explicitly permits trusted local checkpoint objects.

## Deviations from Paper

The original paper uses Llama-2-7B/Llama-3-8B assistants, Llama-3.1-70B as the evaluator/world model, and large-scale PPO/DPO/SimPO fine-tuning. This benchmark preserves the central RLHS computation at smaller scale: procedural consultancy scenarios, immediate versus hindsight preference-pair generation, and DPO optimization of a recommendation policy. The scale-down is necessary for the available two-GPU/30-hour budget and avoids paid or four-GPU 70B judging, while keeping the feedback-conditioning and DPO training procedure explicit.
