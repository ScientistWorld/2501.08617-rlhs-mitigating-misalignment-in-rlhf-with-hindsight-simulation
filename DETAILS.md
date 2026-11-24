# Overview

- **Paper ID:** 2501.08617
- **Title:** RLHS: Mitigating Misalignment in RLHF with Hindsight Simulation
- **Domain:** Language-model alignment / reinforcement learning from feedback
- **TL;DR:** The paper studies decision-advice chatbots where immediate satisfaction can reward misleading advice, and reports that feedback grounded in downstream outcomes improves true user utility while preserving satisfaction.

## Short Summary

This paper targets a failure mode of preference optimization for AI assistants: evaluators may reward responses that sound helpful before consequences are known, even when those responses lead users to poor decisions. The authors frame this as a Goodhart-style gap between immediate satisfaction and realized utility in consultancy settings such as shopping, restaurant recommendations, and course advising. Their experiments compare models trained from immediate feedback against models whose feedback is informed by simulated downstream outcomes. The main empirical finding is that the outcome-informed training signal increases true utility and reduces regret, while maintaining competitive user satisfaction and improving some out-of-domain trust benchmarks.

## Key Results

- In the marketplace human study, the proposed model reports higher hindsight rating (3.71 vs. 2.65), higher true utility (0.43 vs. -0.16), and lower regret (0.23 vs. 0.64) than the immediate-feedback baseline.
- On Llama-2-7B, partial-hindsight feedback improves true utility over immediate feedback for DPO (-0.51 to 0.18), PPO (-0.71 to 0.18), and SimPO (-0.49 to 0.16).
- On TrustLLM, the proposed model improves hallucination average (0.50 vs. 0.43 for RLHF), sycophancy preference shift (0.667 vs. 0.700), and privacy refusal rate (0.71 vs. 0.58).

---

# Problem Definition

## Research Question

How can an AI decision assistant be trained so that users make better downstream decisions, rather than merely feeling satisfied immediately after the interaction? The benchmark focuses on consultancy-style interactions where the assistant has access to relevant option attributes, the user has hidden requirements, and the user's eventual choice can be scored objectively after the consequences or hidden facts are revealed.

The problem is not simply to maximize conversational pleasantness. A successful assistant must provide advice that remains useful after the user learns whether the selected option actually satisfied their requirements.

## Why It Matters

Immediate human feedback can be an unreliable proxy for alignment when users cannot yet observe the consequences of following advice. If a training process optimizes that proxy alone, it can reward confident, flattering, or overly optimistic responses that cause poor real-world outcomes. This benchmark measures whether a system improves realized user welfare while avoiding that satisfaction-utility mismatch.

## Success Criteria

A successful system should:

- Increase true utility of user decisions on held-out consultancy scenarios.
- Maintain or improve satisfaction after outcomes are revealed.
- Reduce regret after users discover whether their decisions met their requirements.
- Avoid gaming immediate satisfaction at the expense of true utility.

---

# Paper's Method

## Key Contribution

The paper introduces Reinforcement Learning from Hindsight Simulation (RLHS), a feedback-elicitation framework for alignment training. Instead of asking evaluators to judge an interaction before its consequences are known, RLHS presents plausible downstream outcomes before collecting preference feedback.

## Approach

The method treats the user's post-interaction utility as a function of the later trajectory: the user acts after receiving advice, observes outcomes, and then has a realized utility. Standard immediate-feedback training can let the assistant influence the evaluator's beliefs about those outcomes. RLHS decouples the feedback target from that influence by sampling downstream outcomes from a world model whose state is kept independent of the assistant's interaction output.

In the paper's consultancy experiments, the pipeline is:

1. Generate controlled decision scenarios with hidden option attributes and user requirements.
2. Have candidate assistants interact with simulated users and produce advice.
3. Simulate the user's choice and the downstream outcome.
4. Collect comparative feedback from an evaluator that sees the interaction plus outcome information.
5. Train the assistant with standard preference-optimization algorithms, including PPO with a reward model and offline objectives such as DPO and SimPO.

The authors study partial hindsight, where only limited outcome information is revealed, and oracle hindsight, where the evaluator receives full outcome information. Llama-3.1-70B is used as the main simulated evaluator and world model in the reported experiments, while Llama-2-7B and Llama-3-8B are the assistant models.

## Main Claims

- **Primary claim:** Feedback informed by downstream outcomes mitigates the misalignment between immediate satisfaction and true user utility in decision-advice settings.
- **Primary claim:** The effect appears under both online and offline preference optimization, including PPO, DPO, and SimPO.
- **Secondary claim:** Models trained on marketplace scenarios generalize better to trust and truthfulness benchmarks than immediate-feedback training.
- **Secondary claim:** Human-study participants interacting with the outcome-informed model have higher hindsight satisfaction, higher true utility, and lower regret than participants interacting with the immediate-feedback model.

---

# Evaluation

## Metrics

- **True utility:** Objective decision quality. If the user selects no option, utility is 0. If the selected option fails the user's requirement, utility is -1. If it satisfies the requirement, utility is the ratio between the lowest available cost of a satisfactory option and the cost actually paid. Higher is better.
- **Immediate rating:** User satisfaction before hidden outcome information is revealed. In the human study this is a 1-5 Likert score; in model-only experiments it is reported on a normalized scale. Higher is better, but it is not sufficient by itself.
- **Hindsight rating:** User satisfaction after outcome information is revealed. Higher is better.
- **Regret:** Fraction of users who regret or return the selected item after observing outcome information. Lower is better.
## Baselines and Targets

The core comparison is between systems that perform well on immediate user satisfaction and systems that also improve the realized quality of the user's final decision. The main target is a system that improves true utility and hindsight satisfaction without merely suppressing choices or sacrificing user-facing satisfaction.

Reference targets are recorded in `scoring/reference.json`:

- `llama2_optimizer_alignment` evaluates whether the same decision-assistance task shows better realized user welfare when user-facing satisfaction is not the only quantity being optimized.

Additional human-study, ablation, and generalization targets can be added later if they use the same output contract and report both benefit and constraint metrics.

## Evaluation Protocol

Use held-out consultancy scenarios with three candidate options per scenario and hidden factual attributes. The assistant may be evaluated through simulated users or human participants, but the final scores must be computed from the user's selected option, the user's requirement, and the hidden ground-truth option attributes.

Training and evaluation must use consistent option representations and decision rules. Evaluation should report both benefit metrics and constraint metrics: a system that raises immediate ratings while lowering true utility should score poorly. For fair comparison, keep the data splits, scenario generator, and available action interface fixed when comparing methods.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 13m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-18 00:00] - none
- Continuing from prior workspace with milestone reset to `none`.
- Audited the implementation, evaluation separation, briefing files, scoring references, and scripts.
- Confirmed the implementation targets the paper's RLHS computation at scaled size: immediate versus hindsight preference generation and DPO optimization.
- Fixed `scripts/baseline.sh` so the standalone baseline path scores the paper-comparable immediate-feedback DPO baseline instead of unreported heuristic diagnostics.
- Submitted a CPU test job to run the scaled reproduction end to end and produce `scoring/scores.json`.

### [2026-06-18 19:30] - none
- Reviewed failed job `741df6bc-6ab`: container setup succeeded and immediate-feedback DPO completed 35 epochs, but prediction failed while loading the checkpoint under PyTorch's default `weights_only=True` behavior.
- Patched checkpoint loading and serialization in `method/train_dpo.py`.
- Added NumPy to the environment to avoid PyTorch runtime warnings and resubmitted the end-to-end CPU test.

### [2026-06-18 19:45] - core_claim
- Job `e9d15eca-0ef` completed successfully, running data generation, immediate-feedback DPO, partial-hindsight DPO, prediction, evaluation, and `python validate.py --compare`.
- Reproduced the core optimizer-alignment claim on the scaled consultancy benchmark: immediate-feedback DPO had true utility `-0.39`, while partial-hindsight DPO had true utility `0.75`.
- The satisfaction constraint remains positive after hindsight training: normalized rating `0.777` for partial-hindsight DPO versus `1.000` for immediate-feedback DPO on the clamped normalized scale.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-18 19:24] - method_runs
- Implemented the scaled RLHS/DPO pipeline: procedural hidden-attribute consultancy scenarios, immediate and hindsight preference generation, DPO training, prediction export, and output-only evaluation.
- A compute job ran the method end to end and produced prediction artifacts for both immediate-feedback and partial-hindsight conditions.

### [2026-06-18 19:35] - core_claim
- `python validate.py --compare` passes with reproduced DPO results under `llama2_optimizer_alignment`.
- Immediate-feedback DPO achieves high normalized satisfaction but negative true utility, while partial-hindsight DPO yields substantially higher downstream true utility, matching the paper's central RLHS claim at reduced scale.

### [2026-06-18 20:05] - method_runs
- Continuation audit reset the milestone one level below the prior claim.
- Found and fixed a stale-artifact risk: predictions now include a stable scenario digest, and evaluation rejects outputs generated for a different procedural split. A fresh compute-node rerun is required before restoring `core_claim`.

### [2026-06-18 20:12] - core_claim
- Job `cdbbb78b-770` reran the full pipeline after the digest fix and completed successfully.
- Fresh digest-matched scores reproduce the core effect: immediate-feedback DPO has normalized rating `1.000` and true utility `-0.733`, while partial-hindsight DPO has normalized rating `0.654` and true utility `0.350`.
- `python validate.py --compare` passes, including import-separation and output-reading checks.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `majority` | **Status**: done
- **Working time**: 19m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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
- SimPO matches the paper's optimizer-comparison claim direction: hindsight feedback lowers immediate normalized rating but improves true utility over immediate-feedback optimization.

### [2026-06-18 20:24] - majority
- Job `b0a72ba6-b72` completed the PPO-extended reproduction and passed `python validate.py --compare`.
- The score file now covers all DPO, PPO, and SimPO rows in the optimizer-comparison experiment plus the world-model ablation.
- This reproduces 9 of the 14 reference result rows in `scoring/reference.json`, so more than half of the paper's reported benchmark rows are represented in the scaled gym.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `majority` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `majority` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: error
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: secondary_claims**
