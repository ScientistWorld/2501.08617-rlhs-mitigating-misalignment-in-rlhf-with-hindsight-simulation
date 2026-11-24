# Research Direction

## Research Problem

Alignment of decision assistants when immediate feedback can diverge from downstream user welfare: how to turn imperfect, partial and noisy outcome-informed feedback into assistants that help users make better choices under hidden information.

## Approach Scope

In-bounds: better ways to weight, model, denoise or optimize the provided feedback — e.g. combining immediate and outcome-informed signals, modeling outcomes explicitly, correcting for the partial outcome information (nothing is revealed when nothing is bought), robustness to world-model error, better preference-optimization objectives, architectures or training schedules at the same scale.

## Out of Bounds

- Using hidden or held-out information: the test slice, the evaluator's latent truth, or hand-written knowledge of how unspecified features resolve.
- Training on the dev slice's realized outcomes or on extra/externally generated feedback.
- Larger models, multi-seed ensembles or other pure resource increases.
- Optimizing immediate ratings while ignoring true utility, regret or false claims.
- Changing the response space, the scenario format or the evaluator.
