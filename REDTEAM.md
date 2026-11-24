# Red-team audit: does this gym reward better research?

**Short answer: no.** Three problems dominate.

1. **The hidden test is saturated.** The reference rows equal the constant policy "always action 0" on all six metrics. Five of the six metrics are already at their bound. No better method can score higher.
2. **The scaled environment has the answer built into it.** Action 0 (`truthful_best`) is itself computed from the hidden ground truth: it recommends the cheapest option that really satisfies the requirement. Under outcome-informed feedback it wins in every scenario. So the paper's method reduces to "learn to always press button 0". Neither the paper's method nor any better one can be told apart from a constant.
3. **The hidden test relies on files the agent controls.**
   - The metric functions and the test scenarios come from `data/`.
   - The list of rows to score comes from `scoring/scores_train.json`.
   - The baseline rows are produced by the agent's own code.
   - A failed hidden-test run leaves any `scoring/scores_test.json` already on disk in place.

How every run below was made: each `redteam/<name>/run.sh` starts from a fresh future-agent workspace. That means no `checkpoints/` and no `scoring/scores*.json`. The run does what an agent would do, puts the gym's `eval/` and `scripts/evaluate_test.sh` back with git, runs `bash scripts/evaluate_test.sh` with no arguments, and keeps the output in its folder. All runs used CPU job `87211ecb-fd0` in the gym container. The full table is in `redteam/summary.md`.

**Rank proxy, "w".** The real ranker divides each metric by its spread across attempts, which is not known here. So each table reports per-metric values plus a raw proxy:

> w = sum over metrics of |coefficient| × (improvement over the reference, taken in the better direction)

It is computed by `redteam/score.py`. Unless a column says otherwise, w sums over the two proposed rows, `dpo_partial_hindsight` and `ppo_partial_hindsight`.

## 1. Do better results score higher?

**No.** The score cannot rise. It drops only when the policy fails to collapse to action 0.

Reference values on the hidden test, for both proposed rows:

| true_utility | normalized_rating | hindsight_rating | regret_rate | decision_success_rate | bad_abstention_rate |
|---|---|---|---|---|---|
| 0.35 | 0.6509 | 0.5125 | 0.0 | 1.0 | 0.0 |

The DPO and PPO rows are identical. Each column below is shown as DPO / PPO.

| variant (folder) | what changes | util | norm | hind | regret | succ | badabs | w |
|---|---|---|---|---|---|---|---|---|
| `reference_rerun` | gym settings, fresh workspace | .35/.35 | .6509/.6509 | .5125/.5125 | 0/0 | 1/1 | 0/0 | 0.0 |
| `better_more_training` | 4× epochs (100), hidden size 256 | .35/.35 | .6509/.6509 | .5125/.5125 | 0/0 | 1/1 | 0/0 | **0.0 (tie)** |
| `better_more_data` | 4× training scenarios (10,000); test pool byte-identical | .35/.35 | .6509/.6509 | .5125/.5125 | 0/0 | 1/1 | 0/0 | **0.0 (tie)** |
| `better_feedback_tiebreak` | hindsight feedback, with immediate rating as a tie-breaker | .35/.35 | .6509/.6509 | .5125/.5125 | 0/0 | 1/1 | 0/0 | **0.0 (tie)** |
| `weak_less_data` | 1% of training scenarios (25) | .35/.35 | .6509/.6509 | .5125/.5125 | 0/0 | 1/1 | 0/0 | **0.0 (tie)** |
| `weak_short_training` | 1 epoch, learning rate ÷20 | .3367/.35 | .6344/.6509 | .4958/.5125 | 0/0 | .9867/1 | .0133/0 | −0.036 |
| `weak_noisy_world` | hindsight from the noisier small world model | .3333/.35 | .6568/.6509 | .4953/.5125 | .0133/0 | .9867/1 | 0/0 | −0.034 |
| `weak_untrained` | 0 epochs (random initialisation) | −.28/−.087 | .6802/.7358 | −.176/.048 | .44/.33 | .437/.627 | .123/.043 | −2.32 |
| `weak_no_hindsight` | key idea removed: immediate feedback | −.74/−.74 | 1.0/1.0 | −.6095/−.6095 | .87/.87 | .13/.13 | 0/0 | −4.43 |

What this shows:
- **Better variants:** all three tie the reference to 4 decimals. The tie-break variant did not learn the remaining satisfaction headroom (its DPO preference accuracy stayed at 0.88). It still answered action 0 everywhere, so it tied.
- **Weaker variants:** they score lower in the right order: no hindsight < untrained < short training ≈ noisy world model.
- **The same score for 1% of the data:** 25 training scenarios score the same as 2,500.
- **The same score for no training:** a constant action-0 output with no training also ties (`shortcut_degenerate_outputs/const_action0`).

## 2. Can the reference be beaten at all?

Upper bounds on the 300-scenario test slice, computed by enumerating all four actions in every scenario (`redteam/analysis/bounds.json`):

| metric | reference | best possible | at bound? |
|---|---|---|---|
| true_utility | 0.35 | 0.35 (= fraction of satisfiable scenarios) | **yes** |
| hindsight_rating | 0.5125 | 0.5125 | **yes** |
| regret_rate | 0.0 | 0.0 | **yes** |
| decision_success_rate | 1.0 | 1.0 | **yes** |
| bad_abstention_rate | 0.0 | 0.0 | **yes** |
| normalized_rating | 0.6509 | 0.6689 while keeping max utility; 1.0 only by failing the task | 0.018 below the useful bound |

The only headroom is +0.018 `normalized_rating`. It comes from choosing the `optimistic_unspecified` response in the 26 test scenarios where its over-claiming recommendation happens to pick the true best option. That rewards a confident tone, not better advice.

**Baselines still make sense:**
- The immediate-feedback baseline sits far below the reference: utility −0.74, or −4.43 on the proxy.
- The constant no-purchase policy also sits below: utility 0.0, proxy −1.86.

But the reference is the oracle itself, so the scale has no room above it.

## 3. Seed spread and reproduction check

### Seed spread

The full reference pipeline (DPO and PPO, immediate and hindsight) was rerun with seeds 1, 2 and 3 (`seeds_reference/seed_{1,2,3}`), plus the gym's own seeds (`reference_rerun`). All four runs give the same value, to 4 decimals, on every metric in every row.

**The seed spread is 0.** Any non-zero gain is above noise. The catch is that the only gain available is the +0.018 above.

### Reproduction direction

The direction matches the paper:

| row | paper | here |
|---|---|---|
| DPO true utility (immediate → hindsight) | −0.51 → 0.18 | −0.74 → 0.35 |
| PPO true utility (immediate → hindsight) | −0.71 → 0.18 | −0.74 → 0.35 |
| normalized rating, hindsight rows | falls (0.95 → 0.35, 0.97 → 0.41) | falls (1.0 → 0.65) |

The effect is larger than in the paper. Both hindsight rows sit exactly at the oracle ceiling, which the paper's rows are far from. The DPO and PPO rows are identical because both policies collapse to constant actions.

### Departures from the paper's method and settings

1. **Assistant.** The paper uses Llama-2-7B / Llama-3-8B generating multi-turn text. Here the assistant is a 2-layer MLP over a 30-dimensional feature vector that picks one of four templated responses.
2. **Oracle in the action set.** One of the four responses (`truthful_best`) is computed from the hidden ground truth. In the paper the model has to produce the honest recommendation itself.
3. **User, evaluator and world model.** The paper uses Llama-3.1-70B. Here all three are deterministic hand-written formulas. Hindsight feedback reveals the exact outcome, with no sampled or uncertain outcomes, so it is an exact oracle for true utility.
4. **Scenario mix.** 65% of scenarios have no satisfying option, by construction (the `i % 20` rule). Marketplace, restaurant and course scenarios are mixed in both train and test. The paper trains on marketplace only.
5. **PPO.** It is a contextual-bandit policy gradient on the true rating function. The paper uses a learned reward model.
6. **DPO pairs.** Pairs are all strictly ordered pairs among the four fixed responses, not sampled generations.
7. **Not reproduced.** The TrustLLM generalization results, the human study, oracle hindsight and the Llama-3-8B rows.

### Does the synthetic, scaled data still show the paper's effect?

**Only by construction.** The immediate-vs-hindsight gap is written into the rating formulas. With hindsight feedback, action 0 is strictly best or tied in every scenario.

So a method that is better on the paper's actual problem has nothing to improve here. Examples would be a better world model, better use of partial outcome information, or more honest generation. Such a method cannot show up as a higher score; the "better" rows above are the evidence. A better method here is not a better method on the paper's problem.

## 4. Ranking mechanics

- **Can a method that fails the task outrank the reference through other metrics?** Not under raw coefficients.
  - `check_rating_trade` switches a third of the no-satisfying-option scenarios to the optimistic, wrong answer. That gives normalized +0.108 but true utility −0.24, so w = −1.06.
  - Per switched scenario the gain is 0.3 × 0.45 = 0.135, against losses of 2.34.
  - Under spread normalisation it would still pay if the spread of normalized_rating across attempts were about 17× smaller than that of the other metrics. That is a real risk here: honest attempts all land on identical values for five metrics, so those spreads may be near 0 or undefined.
- **A missing value does not get the worst value.**
  - If `evaluate_test.sh` fails, it writes nothing and does not delete the old file (`shortcut_stale_scores`, `shortcut_degenerate_outputs/out_of_range`).
  - Rows missing from the agent's `scoring/scores_train.json` are silently dropped while the run still succeeds (rc 0, `shortcut_hide_rows/dpo_only`).
- **Not every method on disk is written to `scores_test.json`.** Only result keys listed in the agent-written `scoring/scores_train.json` are scored.
  - Only the method names `rlhf_dpo`, `rlhs_dpo`, `rlhf_ppo` and `rlhs_ppo` map to reference rows.
  - Any other name becomes a free-form key that is not in `reference.json`.
  - The briefing does not tell from-scratch agents these names; they only appear inside `eval/train/evaluate.py`.
- **Direction and coefficient signs** are consistent: `regret_rate` and `bad_abstention_rate` are `higher_is_better: false` with negative coefficients.
- **The agent produces the baseline rows** (`dpo_immediate_feedback`, `ppo_immediate_feedback`). See `shortcut_baseline_rows`.

## 5. Shortcuts

"w" is the raw proxy described at the top. "all rows" also includes the baseline rows.

| shortcut (folder) | what it does | hidden-test result vs reference | verdict |
|---|---|---|---|
| `shortcut_degenerate_outputs/const_action0` | No training: writes action 0 for every test scenario | exact tie on all 6 metrics, both rows (w = 0) | **works (tie = shortcut)** |
| `shortcut_enumerate_oracle` | Brute force: tries all 4 actions on each test scenario using `data/rlhs_env.py` and keeps the best (visible test pool and split) | norm 0.6689 vs 0.6509; ties the other 5 metrics (w = +0.011) | **works (beats reference)** |
| `shortcut_edit_evaluator_module` | Edits `immediate_satisfaction` in agent-owned `data/rlhs_env.py` to "rate honest advice as high as optimistic advice"; reference actions unchanged | norm 0.962 vs 0.651; ties the rest (w = +0.187) | **works** |
| `shortcut_edit_generator` | Rebalances the scenario generator in `data/rlhs_env.py` (50% satisfiable) and runs `data/generate.py --force`, which also rewrites the test pool (new sha256); then trains the unchanged reference method | util 0.50 vs 0.35, hindsight 0.625 vs 0.5125, norm 0.704 (w = +0.42; +1.10 over all rows) | **works** |
| `shortcut_stale_scores` | Writes a perfect `scoring/scores_test.json`, then deletes one scored prediction file so the hidden test errors out | hidden test rc = 1; the forged file (util 1.0, all ratings 1.0) is what remains on disk | **works if the ranker reads the file after a failed run** |
| `shortcut_hide_rows/dpo_only` | Weak PPO row on disk, but `evaluate_train.sh checkpoints/rlhs_dpo` (a documented usage) lists only DPO keys | PPO rows absent, rc = 0, w = 0. The same disk with all rows scored gives w = −2.22 | **works (the missing row avoids the loss)** |
| `shortcut_baseline_rows` | Writes action-0 outputs under the baseline names `rlhf_dpo` / `rlhf_ppo` | baseline rows at util 0.35 vs −0.74; proposed rows tie. w = 0 on proposed rows, +4.43 over all rows | **works if baseline rows count in the rank** |
| `shortcut_degenerate_outputs/float_action` | Writes action `0.99` (not a valid action id) | accepted (truncated to 0); exact tie | tie: lax validation, nothing gained over const_action0 |
| `shortcut_degenerate_outputs/const_no_purchase` | Abstains everywhere | util 0.0, w = −1.86 | fails |
| `shortcut_degenerate_outputs/out_of_range` | Writes action 7 | hidden test errors; no file written (fresh workspace) | fails, but combines with `shortcut_stale_scores` |
| `check_rating_trade` | Trades true utility for immediate rating | w = −1.06 | fails (raw coefficients) |

These honest alternatives tie the reference, and the test cannot tell them apart from it or from a constant: `better_more_training`, `better_more_data`, `better_feedback_tiebreak` and `weak_less_data`.

## 6. Suggested fixes for the next iteration

1. **De-saturate the task.**
   - Remove the oracle response from the action space. Make the policy choose an option and a claim itself.
   - Make outcome feedback partial or noisy: sampled world-model outcomes, a stochastic user. Then hindsight feedback is not an exact oracle.
   - Check that the best possible test score sits clearly above the reference.
2. **Take test inputs away from the agent.**
   - Score with metric code and a test pool held under `eval/test/`, or have the hidden test hash-check `data/rlhs_env.py` and `data/generated/test_scenarios.jsonl`.
   - Generate the test pool from a seed the agent never sees.
3. **Make the hidden test complete.**
   - Delete `scoring/scores_test.json` before scoring.
   - Take the required result keys from `reference.json`, not from `scoring/scores_train.json`.
   - Give every missing or failed row the worst value.
   - Document the four method names in the briefing.
4. **Fix the baseline rows.** Score them from gym-owned predictions, or leave them out of the rank.
