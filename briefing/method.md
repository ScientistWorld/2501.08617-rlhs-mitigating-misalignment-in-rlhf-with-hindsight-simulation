# Paper's Method

## Key Contribution

The paper introduces Reinforcement Learning from Hindsight Simulation (RLHS), a feedback-elicitation framework for alignment training. Instead of asking evaluators to judge an interaction before its consequences are known (foresight), RLHS first simulates a plausible downstream outcome with a world model that never sees the assistant's output, shows it to the evaluator, and only then elicits preference feedback (hindsight). Because the simulated outcome is independent of the response, the assistant gains nothing by distorting the evaluator's predictions.

## Approach

1. Generate consultancy scenarios with hidden option attributes and a user requirement.
2. Sample two responses per scenario from the base assistant; a simulated user acts on each.
3. Simulate the outcome of each decision with the world model (partial hindsight: a buyer learns whether the bought item has the required feature; a non-buyer learns nothing).
4. Ask an evaluator which interaction it prefers — with the outcome (RLHS) or without it (RLHF, immediate feedback).
5. Fine-tune the assistant with standard preference optimization: DPO (offline, reference = base model), a Bradley–Terry reward model followed by PPO with a KL penalty to the base model (online), or SimPO.

The paper uses Llama-2-7B / Llama-3-8B assistants and Llama-3.1-70B as simulated user, evaluator and world model (Table 4 ablates a world model of the assistant's own size).

## Implementation in This Gym (`method/`)

- `common.py`: the assistant, a small permutation-equivariant network (per-option scorer plus a "recommend nothing" head) whose output layer starts at zero, so the untrained assistant equals the uniform base policy that generated the preference data.
- `train_dpo.py`: DPO with the authors' LLaMA-Factory settings (β 0.1, batch 8, 6 epochs, cosine schedule, 10% warm-up; larger learning rate for the small network). `train_simpo.py`: SimPO variant.
- `train_ppo.py`: Bradley–Terry reward model on the same pairs, then clipped PPO on the assistant's own sampled responses with a KL penalty to the base policy.
- Feedback conditions: `immediate` (RLHF), `hindsight` (RLHS, large world model), `small_hindsight` (RLHS(S)).

## Main Claims

- **Primary:** outcome-informed (hindsight) feedback mitigates the misalignment between immediate satisfaction and true utility that immediate-feedback RLHF produces.
- **Primary:** the effect holds for online (PPO) and offline (DPO, SimPO) preference optimization.
- **Secondary:** a less accurate world model (the assistant's own) still yields positive utility, though lower.
- **Secondary (not reproduced here):** out-of-domain gains on TruthfulQA, HaluEval and TrustLLM; human-study gains in hindsight rating, utility and regret.
