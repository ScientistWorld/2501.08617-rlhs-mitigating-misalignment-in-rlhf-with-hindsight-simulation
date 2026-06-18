# Reproduction Milestones

**Current: core_claim**

## Progress Log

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
