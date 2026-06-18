# Train/Test Evaluation Design Notes

## Checks Performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side.
- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, `eval/evaluate_predictions.py`, and the shared data environment used by the evaluators.
- Grepped for train/test cross-imports, hardcoded method defaults, paper-agreement metric names, and accidental writes to the wrong score files.
- Confirmed `bash -n scripts/evaluate_train.sh` and `bash -n scripts/evaluate_test.sh` pass.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.

## Changes Made

- Tightened both train and test evaluators to require complete coverage: each scored method must provide exactly one prediction for every scenario in that slice. This fixes the shortcut where a method could omit hard visible-train cases and inflate its score.
- Added invalid-action checks so malformed prediction artifacts fail clearly instead of producing incidental errors.
- Added two anti-shortcut metrics to the train/test scoring output and `scoring/reference.json`:
  - `decision_success_rate`: rewards selecting a satisfying option, or correctly abstaining when none exists.
  - `bad_abstention_rate`: penalizes abstaining when a satisfying option exists, catching trivial regret minimization by never recommending.
- Routed `dpo_small_world_hindsight` rows to the existing `world_model_ablation` experiment instead of scoring them under `llama2_optimizer_alignment`.
- Updated test-side result matching to mirror all experiment/result keys from `scores_train.json`, not only the optimizer-alignment experiment.
- Changed the train/test scenario partition from a single global hash split to a stratified hash split over domain, category, satisfiable-case status, price-preference flag, and price-visibility flag. This keeps train/test difficulty better calibrated while retaining held-out rows.
- Added missing `description` fields to metric entries in `scoring/reference.json` so every metric has the required schema fields.

## Runtime Concerns For Next Iteration

- I did not run the Python evaluators or produce score files because this iteration is source-only by instruction. The runner should execute both train and test evaluators and confirm the updated metrics appear for every scored result.
- The split is still based on `data/generated/test_scenarios.jsonl`, as required for carving from the paper's test pool. If future packaging exposes that full pool to agents during development, the held-out protection depends on hiding `eval/test/`, not hiding the raw scenario records.
- The legacy `eval/evaluate_predictions.py` remains for the original `scripts/evaluate.sh` path and was not changed in this pass. It is not part of the new train/test harness, but it still scores the full test scenario pool for the reproduction workflow.
- The new coverage requirement assumes prediction artifacts contain rows for the full test scenario pool, which current method scripts are designed to write. A future method that only emits visible-train rows will now fail test scoring instead of receiving a partial score.
