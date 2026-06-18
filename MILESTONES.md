# Reproduction Milestones

**Current: none**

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

## Stop Justification
- Not stopped. The earlier `secondary_claims` claim was downgraded after an implementation-integrity audit found the feedback pipeline was too direct. A corrected RLHS simulation pipeline has been implemented and is awaiting a compute-node rerun.
