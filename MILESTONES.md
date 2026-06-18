# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-18 19:24] - method_runs
- Implemented the scaled RLHS/DPO pipeline: procedural hidden-attribute consultancy scenarios, immediate and hindsight preference generation, DPO training, prediction export, and output-only evaluation.
- A compute job ran the method end to end and produced prediction artifacts for both immediate-feedback and partial-hindsight conditions.

### [2026-06-18 19:35] - core_claim
- `python validate.py --compare` passes with reproduced DPO results under `llama2_optimizer_alignment`.
- Immediate-feedback DPO achieves high normalized satisfaction but negative true utility, while partial-hindsight DPO yields substantially higher downstream true utility, matching the paper's central RLHS claim at reduced scale.
