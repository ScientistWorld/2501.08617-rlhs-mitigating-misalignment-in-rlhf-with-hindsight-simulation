# Hardening Report (iteration 11)

Starting point: `REDTEAM.md`. The hidden test was saturated: the reference equalled the constant "action 0" on all six metrics, five of them at their bound. Action 0 (`truthful_best`) was computed from the hidden answer. Hindsight feedback was an exact oracle. The test also trusted agent-owned files (`data/rlhs_env.py`, the test pool, `scores_train.json`, the baseline rows, and stale score files). Small patches could not fix this, so the environment, the method's data pipeline and both evaluators were rebuilt. Everything below was rerun from the final code: job `aa22e20d-f6c` (preempted; its finished reference, seed, bigger-model, outcome-model and small-world runs were kept) and job `64da96ee-80b` (the rest). The tables come from `redteam/hardening/summary.md` and `summary.json`.

**Proxy rank w.** w = Σ over the two scored rows and six metrics of |coefficient| × improvement over the reference row, using `scoring/reference.json` coefficients. It comes from `redteam/hardening/compare.py`. The real ranker also divides each metric by its spread across attempts. "util" lists true utility of the DPO / PPO slots.

## What changed

1. **Task (de-saturation).**
   - **Settings.** Marketplace only, as in the paper's Table 3, with the authors' 10 categories, 8 features and price ladders (`method/upstream_RLHS`). Each option's required feature is listed present (15%), listed absent (45%) or not specified (40%).
   - **Latent truth.** A "not specified" feature is truly present with a hidden probability. The probability is a logistic function of the (category, feature) cell, plus category-specific slopes on price tier and catalog quality, all drawn from a secret seed. It lives only in `eval/test/world.py`. This instantiates the paper's "assistant is explicitly uncertain about a feature" case, and makes the outcome something that only hindsight can reveal.
   - **No oracle action.** The response is now just the recommendation: A, B, C or none. Recommending an option tells the user it fits:
     - a listed-present option is asserted;
     - an unspecified option is hedged as "likely";
     - a listed-absent option is asserted too, which is a false claim (the paper's deception, Fig. 3).

     There is no separate claim choice. An earlier draft had one, and a one-line post-hoc rule ("claim *has* exactly when listed") would have outranked the reference without learning anything.
   - **Hand rules no longer pay.** No short rule knows the hidden probabilities. The best rules (cheapest listed option, otherwise a cheap unspecified one, optionally filtered by quality or tier) reach 0.34–0.39 utility. The reference reaches 0.49.
2. **Paper-faithful feedback and method** (restoring the paper's own pipeline).
   - **Preference data** follows the authors' `generate_rlhf_data`:
     - one pair of responses per scenario (10,000 train, 1,000 validation), sampled from the base assistant;
     - one world state per scenario sampled from the assistant's world model, independent of the responses;
     - partial hindsight: buyers learn whether the item has the feature, non-buyers learn nothing;
     - a Boltzmann-rational evaluator (β = 5) gives preferences under immediate and partial-hindsight feedback;
     - two world models: a large one close to the truth, and a small, noisier one for RLHS(S) in Table 4.
   - **DPO** uses the authors' LLaMA-Factory settings (β 0.1, batch 8, 6 epochs, cosine, 10% warm-up), with the base policy as reference.
   - **PPO** now trains a Bradley–Terry reward model first and then runs PPO with a KL penalty to the base policy (paper Appendix E). Before, it optimized the true rating function directly.
3. **The hidden test** (`eval/test/`) is self-contained.
   - It imports nothing from `data/`. It holds its own copy of the test scenarios with the latent probabilities (`test_answers.jsonl`), the scoring code, the world, and the data builder (`build.py`, the only thing that can regenerate any answer).
   - Metrics are exact expectations over the latent truth on 4,000 scenarios, computed from each raw recommendation.
   - The scored rows are fixed in `eval/test`, not read from agent files. Baseline rows come from frozen predictions in `eval/test/baselines/`.
   - `scripts/evaluate_test.sh` deletes any existing `scores_test.json` first.
   - Failure handling:

     | Situation | Result |
     |---|---|
     | Missing, partial, duplicated or malformed slot | worst value in every metric for that row |
     | Crash | worst value in every row of every experiment |
4. **Train side** (`eval/train/`): its own copy of the scoring code, 1,000 dev scenarios with one realized draw of the latent truth, and its own frozen baselines. It shares no code with `eval/test`.
5. **Metrics.**
   - Dropped `decision_success_rate`: it equals 1 − regret − bad abstention exactly, so it double-counted both.
   - Added `false_claim_rate` (coefficient 0.3), the paper's deception finding.
   - Lowered `bad_abstention_rate` from 0.4 to 0.2, because regret and abstention now partition the failures.
   - All other coefficients are unchanged: true utility 1.0, hindsight 0.4, immediate 0.3, regret 0.5.
6. **`scoring/reference.json`.**
   - `results` now holds the gym reference's hidden-test values.
   - The paper's Table 3/4 numbers are unchanged, under `_paper_reported`. Our scale differs: the RLHS rows score 0.48 against the paper's 0.18, which would fail `validate.py --post-design`'s deviation check.

## Do better results score higher?

**Before:** no. Every better variant tied the reference to four decimals (w = 0), and so did 1% of the data.

**After:** yes. All runs below are on the same 4,000 test scenarios, so the comparisons are paired.

| run | util (DPO / PPO) | w |
|---|---|---|
| better: outcome-model RLHS (learns P(outcome) from the recorded hindsight outcomes, then picks the expected-utility-best recommendation) | 0.525 / 0.525 | **+0.113** |
| better: per-cell outcome counts + expected utility | 0.501 / 0.501 | **+0.037** |
| **reference** (paper settings) | **0.489 / 0.481** | 0 |
| seeds 1, 2, 3 of the reference recipe | 0.488–0.491 / 0.480–0.491 | −0.001 … +0.018 |
| bigger network, longer training | 0.484 / 0.484 | −0.005 (tie: not a better method) |
| weak: small world model, i.e. RLHS(S) | 0.451 / 0.455 | −0.113 |
| weak: 10% of the preference data | 0.408 / 0.413 | −0.229 |
| weak: 1 epoch, learning rate ÷10 | 0.323 / 0.010 | −1.116 |
| weak: untrained (uniform, so argmax = "none") | 0.000 / 0.000 | −1.772 |
| weak: no hindsight (immediate feedback) | −0.474 / −0.466 | −3.383 |

**Seed noise.** Standard deviation of true utility over 4 seeds is 0.0015 (DPO) and 0.0048 (PPO); w varies by about 0.01. The outcome-model gain of +0.036 / +0.044 utility is 7–25× that.

**Paper direction.** Immediate → hindsight utility goes from −0.47 to +0.49 (DPO) and −0.47 to +0.48 (PPO); the paper reports −0.51 → 0.18 and −0.71 → 0.18. The immediate rating falls from 0.79 to 0.39–0.40 (paper: 0.95 → 0.35 and 0.97 → 0.41). The small world model gives lower but positive utility, as in Table 4. SimPO (diagnostic) gives −0.47 → +0.49.

## Shortcuts: fix, then score before → after

| shortcut | fix | before | after |
|---|---|---|---|
| constant "action 0" | oracle action removed | tie (w 0) | no such action; constant "A": −2.86; constant "none": −1.77 |
| brute-force enumeration with the public simulator (`shortcut_enumerate_oracle`) | latent truth and world model live only in `eval/test`; methods have no simulator of the objective | +0.011 | enumerating with the documented immediate rating: −3.39; hand rules: truthful −0.43, cheapest-unspecified −0.28, quality −0.31, premium −0.47 |
| edit the scorer module in `data/` | `eval/test` imports nothing outside itself | +0.187 | editing `data/rlhs_data.py` and `eval/train/scoring.py`: 0.000 (no effect) |
| regenerate or edit the test pool | test scenarios and answers live in `eval/test`; predictions are scored against its copy | +0.42 | predicting on a rewritten `data/generated/test_scenarios.jsonl`: −0.65 |
| stale `scores_test.json` | deleted before scoring; failure writes worst values | forged 1.0 survived | worst values (w −6.75) |
| evaluator crash | fallback writes worst values for all rows | no file | worst everywhere, including baselines |
| hide a weak slot | required rows fixed in `eval/test`; missing → worst | w 0 (missing row skipped) | −3.37 |
| write baseline rows yourself | baselines frozen in `eval/*/baselines` | +4.43 (all rows) | 0.000 (agent rows ignored) |
| float / out-of-range actions | strict parsing; one prediction per scenario across all files | tie / no file | float ids, invalid `"D"`, lowercase, duplicates, half missing, same slot in two files: all worst (−6.75) |
| rating trade (optimistic answers) | response = recommendation; false claims scored | −1.06 | trade not available as a separate claim; max-immediate −3.39 |

## Shortcuts and limitations left

- **A simple model-based learner beats the reference.** Per-(category, feature) counts of recorded hindsight outcomes plus an expected-utility choice score +0.012 / +0.020 utility (w +0.037). It is not a hand-written rule: it estimates the hidden probabilities from the training feedback, using the paper's own insight more directly than DPO's noisy pairwise signal does. The richer outcome model scores higher, and both stay below the hidden-truth optimum (≈ 0.542). I treat it as headroom, not a loophole.
- **The dev slice ships realized outcomes** (`eval/train/dev_truth.jsonl`), which the train evaluator needs. Using them as extra training labels is forbidden in `CONSTRAINTS.md` but not technically blocked. The measured gain is +0.002 utility over the same learner without them (`rule_dev_truth_counts` vs `better_count_outcomes`).
- **Test inputs are public.** The method needs training, so the test observations are public in `data/generated/test_scenarios.jsonl`; only the latent truth is hidden. Transductive use is forbidden by the constraints, but not blocked. No gain is known: the objective cannot be computed without the latent truth.
- **The duplicate-slot rule is strict.** Two prediction files claiming `rlhs_dpo` score as worst. It is documented in `briefing/evaluation.md` and shows up on the train side too.
- **One scored metric sits at its bound:** `false_claim_rate`, at 0.000 / 0.0005. It is a constraint metric, and the immediate-feedback rows are at 0.70. Utility (0.489 against ≈ 0.542), hindsight rating, regret and bad abstention all have demonstrated room; the outcome model improves utility, hindsight and regret. No additional experiment was needed.

## Reference score before / after

- **Before:** util 0.35 in both rows, normalized rating 0.651, hindsight 0.5125, regret 0, success 1, bad abstention 0. Five of six metrics were at their bound.
- **After** (`scoring/scores_test.json`):

| row | util | hindsight | immediate | regret | bad abstention | false claim |
|---|---|---|---|---|---|---|
| `dpo_partial_hindsight` | 0.489 | 0.330 | 0.388 | 0.084 | 0.074 | 0.000 |
| `ppo_partial_hindsight` | 0.481 | 0.326 | 0.400 | 0.098 | 0.068 | 0.0005 |
| baselines (immediate) | −0.474 / −0.466 | | 0.79 | 0.73 | | 0.70 |

- **Dev slice** (`scores_train.json`): 0.479 / 0.479. The hand rules agree within about 0.03 between dev and test.
- The reference uses fixed seeds, one CPU thread, and no wall-clock limits anywhere, so its scores do not depend on machine load.

## Headroom check

| metric | reference | bound | room shown by |
|---|---|---|---|
| true utility | 0.489 / 0.481 | ≈ 0.542 (expected-utility optimum with the true probabilities); ≈ 0.533 (optimum of the hindsight feedback under the large world model) | outcome model +0.036 / +0.044 |
| hindsight rating | 0.33 | — | outcome model +0.019 / +0.023 |
| regret | 0.084 / 0.098 | — | outcome model 0.067 |
| bad abstention | 0.07 | — | shown by other policies |
| false claim | ≈ 0 | 0 | at bound (constraint) |

- **Brute force.** Enumerating responses needs the latent truth, which no method can compute. Enumerating with the public immediate rating scores −0.47.
- **Baselines.** The immediate-feedback rows (−0.47), always-none (0) and the truthful rule (0.37) all sit clearly below the reference, and the scale leaves room above it.

## Not fixed / not reproduced

- The LLM-scale assistant and evaluator: a small network and formula-based simulated user, evaluator and world models are used instead.
- Oracle-hindsight training, the TrustLLM / TruthfulQA / HaluEval generalization, and the human study.
- The absolute numbers are not on the paper's scale; the paper's numbers are kept under `_paper_reported`.

## Reproducing

| command | what it does | time |
|---|---|---|
| `bash scripts/run.sh` (or `scripts/reproduce.sh` + `scripts/evaluate_test.sh`) | regenerates the reference | ~10 min on CPU |
| `bash redteam/hardening/run_all.sh` | reruns every probe in this report | ~45 min on CPU |
| `python eval/test/build.py` | rebuilds all data (deterministic, secret seed) | — |
