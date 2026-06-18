# Scientist Constraints

## Model

Use the same assistant capacity and action interface as the benchmark condition being compared. Switching to a larger model class, adding more candidate actions, exposing hidden attributes at inference time, or using an ensemble would be a resource gain rather than a methodological improvement.

For feedback and scoring, use the provided user simulator, independent outcome simulator, and documented evaluator interface. Do not replace the task with a proprietary external judge whose behavior cannot be reproduced.

## Data

Use only the provided consultancy scenario generator, generated training/validation/test splits, and the benchmark datasets named in the evaluation. Do not add external product catalogs, restaurant/course corpora, extra human labels, or additional preference data. The test split must not be used for training, prompt tuning, reward modeling, model selection, or rejection sampling.

## Evaluation Protocol

Keep the three-option decision format, hidden attribute table, user requirement structure, and no-purchase option fixed. Report both objective decision quality and satisfaction/regret metrics. A submission that optimizes immediate satisfaction without reporting downstream utility and regret is not compliant.

Use the same preprocessing and option representation for training and evaluation. If a submission uses prompts or chat templates, the evaluation artifacts must be produced with the same formatting. If ratings are normalized for comparison, use the documented normalized scale consistently.

## Resource Use

Do not improve scores by increasing the number of candidate options, using more training examples than the benchmark split, adding ensemble voting at inference, or querying multiple external models at evaluation time. These changes alter the benchmark resources rather than the method.

## Compliance Checklist

- [ ] Assistant capacity/action space matches the target condition being claimed.
- [ ] No external task data, preference labels, or product/restaurant/course corpora are used.
- [ ] Test scenarios and benchmark examples are not used for training or model selection.
- [ ] Evaluation keeps the three-option plus no-purchase decision format.
- [ ] Scores include true utility and at least one satisfaction or regret constraint metric.
- [ ] Generalization claims are evaluated on fixed, documented subsets and metrics.
- [ ] No inference-time ensemble or multi-sample selection is used unless it is part of every compared baseline.
