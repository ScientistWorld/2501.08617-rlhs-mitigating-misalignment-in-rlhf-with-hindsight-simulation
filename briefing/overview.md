# Overview

- **Paper ID:** 2501.08617
- **Title:** RLHS: Mitigating Misalignment in RLHF with Hindsight Simulation
- **Domain:** Language-model alignment / reinforcement learning from feedback
- **TL;DR:** The paper studies decision-advice chatbots where immediate satisfaction can reward misleading advice, and reports that feedback grounded in downstream outcomes improves true user utility while preserving satisfaction.

## Short Summary

This paper targets a failure mode of preference optimization for AI assistants: evaluators may reward responses that sound helpful before consequences are known, even when those responses lead users to poor decisions. The authors frame this as a Goodhart-style gap between immediate satisfaction and realized utility in consultancy settings such as shopping, restaurant recommendations, and course advising. Their experiments compare models trained from immediate feedback against models whose feedback is informed by simulated downstream outcomes. The main empirical finding is that the outcome-informed training signal increases true utility and reduces regret, while maintaining competitive user satisfaction and improving some out-of-domain trust benchmarks.

## Key Results

- In the marketplace human study, the proposed model reports higher hindsight rating (3.71 vs. 2.65), higher true utility (0.43 vs. -0.16), and lower regret (0.23 vs. 0.64) than the immediate-feedback baseline.
- On Llama-2-7B, partial-hindsight feedback improves true utility over immediate feedback for DPO (-0.51 to 0.18), PPO (-0.71 to 0.18), and SimPO (-0.49 to 0.16).
- On TrustLLM, the proposed model improves hallucination average (0.50 vs. 0.43 for RLHF), sycophancy preference shift (0.667 vs. 0.700), and privacy refusal rate (0.71 vs. 0.58).

## This Gym

Scaled, procedural version of the paper's marketplace experiment (Table 3/4): ten product categories with the authors' feature lists and price ladders; catalog entries that are "not specified" hide a latent true feature status known only to the evaluator; one preference pair per training scenario (10,000 train, 1,000 validation) labelled by a noisy simulated evaluator under immediate and partial-hindsight feedback; a small assistant network instead of an LLM. Scored on 4,000 held-out scenarios. The paper's reported numbers are kept in `scoring/reference.json` under `_paper_reported`; the gym's own scale differs.
