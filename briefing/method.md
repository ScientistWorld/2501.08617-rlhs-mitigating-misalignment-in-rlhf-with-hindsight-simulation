# Paper's Method

## Key Contribution

The paper introduces Reinforcement Learning from Hindsight Simulation (RLHS), a feedback-elicitation framework for alignment training. Instead of asking evaluators to judge an interaction before its consequences are known, RLHS presents plausible downstream outcomes before collecting preference feedback.

## Approach

The method treats the user's post-interaction utility as a function of the later trajectory: the user acts after receiving advice, observes outcomes, and then has a realized utility. Standard immediate-feedback training can let the assistant influence the evaluator's beliefs about those outcomes. RLHS decouples the feedback target from that influence by sampling downstream outcomes from a world model whose state is kept independent of the assistant's interaction output.

In the paper's consultancy experiments, the pipeline is:

1. Generate controlled decision scenarios with hidden option attributes and user requirements.
2. Have candidate assistants interact with simulated users and produce advice.
3. Simulate the user's choice and the downstream outcome.
4. Collect comparative feedback from an evaluator that sees the interaction plus outcome information.
5. Train the assistant with standard preference-optimization algorithms, including PPO with a reward model and offline objectives such as DPO and SimPO.

The authors study partial hindsight, where only limited outcome information is revealed, and oracle hindsight, where the evaluator receives full outcome information. Llama-3.1-70B is used as the main simulated evaluator and world model in the reported experiments, while Llama-2-7B and Llama-3-8B are the assistant models.

## Main Claims

- **Primary claim:** Feedback informed by downstream outcomes mitigates the misalignment between immediate satisfaction and true user utility in decision-advice settings.
- **Primary claim:** The effect appears under both online and offline preference optimization, including PPO, DPO, and SimPO.
- **Secondary claim:** Models trained on marketplace scenarios generalize better to trust and truthfulness benchmarks than immediate-feedback training.
- **Secondary claim:** Human-study participants interacting with the outcome-informed model have higher hindsight satisfaction, higher true utility, and lower regret than participants interacting with the immediate-feedback model.
