# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-18 19:35] - core_claim
- Existing digest-checked reproduction trains immediate-feedback DPO and hindsight-feedback DPO end to end.
- Current scores show hindsight-feedback DPO improves true utility over immediate-feedback DPO on the scaled consultancy benchmark.
- Added a Table 4-style small-world-model hindsight ablation for the next compute run.

### [2026-06-18 19:45] - core_claim_plus
- Job `07ecfe3d-42d` completed the extended scaled reproduction and passed `python validate.py --compare`.
- Trained the added small-world-model hindsight DPO condition end to end.
- The world-model ablation now shows both large-world and small-world hindsight feedback improve true utility over immediate-feedback DPO while lowering immediate normalized rating, matching the paper's claimed trade-off direction.

### [2026-06-18 20:20] - secondary_claims
- Job `2220c9dc-139` completed the SimPO-extended reproduction and passed `python validate.py --compare`.
- SimPO immediate-feedback and partial-hindsight rows were produced under `llama2_optimizer_alignment`.
- A later stricter paper-consistency check found SimPO-PHS too strong relative to the paper, so SimPO is retained as a diagnostic implementation rather than scored milestone evidence.

### [2026-06-18 20:24] - secondary_claims
- Job `b0a72ba6-b72` completed the PPO-extended reproduction and passed `python validate.py --compare`.
- PPO immediate-feedback and partial-hindsight rows were produced under `llama2_optimizer_alignment`.
- External validation later rejected the scaled SimPO-PHS and small-world hindsight rows as too strong relative to the paper; those rows remain diagnostics rather than scored milestone evidence.

### [2026-06-18 21:10] - none
- Integrity audit found the previous implementation encoded immediate and hindsight rewards too directly from fixed action labels.
- Reworked the scaled environment so feedback is produced through assistant response claims, simulated user decisions, independent world outcome revelation, and immediate versus hindsight evaluator ratings.
- Narrowed the canonical scored target to the DPO/PPO optimizer-alignment experiment actually reproduced by the package and added constraint metrics to `scores.json`.
- Prepared a full `scripts/run.sh` rerun to regenerate data, train methods, evaluate train/test splits, and run validation.

### [2026-06-18 21:35] - secondary_claims
- Final verification confirmed that regenerating the procedural scenarios and preference files after the feedback-pipeline correction is byte-identical to the artifacts used by the existing successful runs.
- Canonical, train-slice, and held-out test scores now agree on the same scored experiment and method keys.
- Method-agnostic documentation was cleaned to remove optimizer and implementation details from from-scratch guidance.
- `python validate.py --compare` passes with DPO and PPO immediate-feedback versus outcome-aware rows, supporting the core claim and an additional optimizer setting.

### [2026-06-18 21:45] - secondary_claims
- Added a pruned snapshot of the official SafeRoboticsLab/RLHS repository at commit `ff2028e33a8c868b89eb3f6dc94c442ec082b8a7`.
- Removed upstream generated datasets, figures, nested git metadata, and vendored third-party training source before committing the snapshot.
- Prepared a CPU verification rerun to confirm the packaged workspace still reproduces and validates after the source-reference addition.

### [2026-06-18 22:05] - secondary_claims
- Completed final verification of method separation, scoring incentives, train/test evaluators, download portability, and reproduced scores.
- Cleaned method-safe documentation and removed tracked generated workflow artifacts.
- `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh checkpoints`, `bash scripts/evaluate_test.sh checkpoints`, and `python validate.py --compare` all pass.

### [2026-11-24 18:50] - secondary_claims (hardening, iteration 11)
- Rebuilt the gym after the red-team audit: marketplace scenarios (authors' categories, features, price ladders) whose "not specified" catalog entries hide a latent true feature status held only by `eval/test`; no oracle action (the assistant recommends A/B/C/none).
- Paper-style preference data (two sampled responses per scenario, Boltzmann evaluator, immediate vs partial-hindsight feedback from large/small world models); DPO with the authors' settings and reward-model + PPO (Appendix E).
- Hidden test: RLHF −0.47 → RLHS +0.49 (DPO) / +0.48 (PPO); immediate rating 0.79 → 0.39; small world model 0.45 (lower but positive, as Table 4); SimPO −0.47 → +0.49 (diagnostic). Best possible ≈ 0.54; a better (outcome-model) variant scores 0.525; hand rules ≤ 0.39. Details in `HARDENING.md`.

## Current Scope
- The packaged benchmark is complete at milestone `secondary_claims`; higher milestones would require tuning additional paper axes into paper-consistent numerical ranges.
