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

## Stop Justification
- Stopping at `secondary_claims`: the reusable environment validates the core DPO hindsight-vs-immediate comparison and the PPO optimizer variant. SimPO and small-world-model implementations are present as diagnostics, but their scaled scores need tuning before they can be claimed against the paper.
