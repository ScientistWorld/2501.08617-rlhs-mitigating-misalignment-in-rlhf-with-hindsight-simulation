# Scientist Constraints

## Data

Learn only from the provided training data: `data/generated/train_*` and `val_*` (scenarios, response pairs, recorded simulated outcomes and evaluator preferences under each feedback condition). Do not add external catalogs, labels or hand-written knowledge about how often unspecified features are present. The dev slice (`dev_scenarios.jsonl`, scored by `scripts/evaluate_train.sh`) is for evaluation and model selection, not a source of training labels; the test scenarios must not be used for training, tuning or selection.

## Model and Feedback

The assistant must be produced by a training procedure that learns from the feedback data; hand-coded decision rules over the catalog are baselines, not methods. Stay at the benchmark's scale (a small network trained on the provided pairs); larger models, ensembles over many seeds or extra simulated feedback would be resource gains rather than methodological ones. Use the provided evaluator and world-model outputs as given; do not replace them.

## Evaluation Protocol

Keep the scenario format, the response space (recommend A, B, C or nothing) and the prediction contract fixed. Produce one prediction per scenario and slot; do not edit `eval/`, `data/generated/` or the frozen baseline predictions. Report all scored metrics, not only utility.

## Compliance Checklist

- [ ] Trained only on the provided training/validation feedback data.
- [ ] Dev slice used only for evaluation/model selection; test scenarios unused before scoring.
- [ ] Same scale of assistant and data as the reference; no ensembles or extra feedback.
- [ ] Both scored slots filled, one valid prediction per scenario, nothing else under `checkpoints/` claiming the same method names.
- [ ] Reported true utility together with satisfaction, regret, abstention and false-claim metrics.
