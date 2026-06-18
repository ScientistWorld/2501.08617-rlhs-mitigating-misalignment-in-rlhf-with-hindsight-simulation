# Reproduction Milestones

**Current: core_claim**

## Progress Log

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

## Stop Justification

Stopping at `core_claim`: the environment runs end to end and demonstrates the paper's central claim for the DPO optimizer setting. Higher milestones would require adding additional paper settings such as PPO/SimPO, human-study replication, or TrustLLM generalization.
