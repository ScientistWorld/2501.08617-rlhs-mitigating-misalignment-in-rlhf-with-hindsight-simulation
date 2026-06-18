# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-18 19:35] - core_claim
- Existing digest-checked reproduction trains immediate-feedback DPO and hindsight-feedback DPO end to end.
- Current scores show hindsight-feedback DPO improves true utility over immediate-feedback DPO on the scaled consultancy benchmark.
- Added a Table 4-style small-world-model hindsight ablation for the next compute run.

### [2026-06-18 19:45] - core_claim_plus
- Job `07ecfe3d-42d` completed the extended scaled reproduction and passed `python validate.py --compare`.
- Trained the added small-world-model hindsight DPO condition end to end.
- The world-model ablation now shows both large-world and small-world hindsight feedback improve true utility over immediate-feedback DPO while lowering immediate normalized rating, matching the paper's claimed trade-off direction.

## Stop Justification
- Not stopping; a SimPO optimizer variant has been added and the next job will test whether the optimizer-comparison axis can raise the milestone beyond `core_claim_plus`.
