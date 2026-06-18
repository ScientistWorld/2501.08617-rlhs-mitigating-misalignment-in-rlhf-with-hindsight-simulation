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
- SimPO matches the paper's optimizer-comparison claim direction: hindsight feedback lowers immediate normalized rating but improves true utility over immediate-feedback optimization.

## Stop Justification
- Not stopping; a PPO optimizer variant is being added to complete the lightweight Table 3 optimizer comparison before wrap-up.
