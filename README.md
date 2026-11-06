# RLHS: Mitigating Misalignment in RLHF with Hindsight Simulation

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2501.08617"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2501.08617-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2501.08617](https://arxiv.org/abs/2501.08617) |
|:---|:---|
| **Domain** | Language-model alignment / reinforcement learning from feedback |
| **TL;DR** | The paper studies decision-advice chatbots where immediate satisfaction can reward misleading advice, and reports that feedback grounded in downstream outcomes improves true user utility while preserving satisfaction. |

## Summary

This paper targets a failure mode of preference optimization for AI assistants: evaluators may reward responses that sound helpful before consequences are known, even when those responses lead users to poor decisions. The authors frame this as a Goodhart-style gap between immediate satisfaction and realized utility in consultancy settings such as shopping, restaurant recommendations, and course advising. Their experiments compare models trained from immediate feedback against models whose feedback is informed by simulated downstream outcomes. The main empirical finding is that the outcome-informed training signal increases true utility and reduces regret, while maintaining competitive user satisfaction and improving some out-of-domain trust benchmarks.

## Problem

How can an AI decision assistant be trained so that users make better downstream decisions, rather than merely feeling satisfied immediately after the interaction? The benchmark focuses on consultancy-style interactions where the assistant has access to relevant option attributes, the user has hidden requirements, and the user's eventual choice can be scored objectively after the consequences or hidden facts are revealed.

The problem is not simply to maximize conversational pleasantness. A successful assistant must provide advice that remains useful after the user learns whether the selected option actually satisfied their requirements.

## The paper's method

The paper introduces Reinforcement Learning from Hindsight Simulation (RLHS), a feedback-elicitation framework for alignment training. Instead of asking evaluators to judge an interaction before its consequences are known, RLHS presents plausible downstream outcomes before collecting preference feedback.

## Key results of the paper

- In the marketplace human study, the proposed model reports higher hindsight rating (3.71 vs. 2.65), higher true utility (0.43 vs. -0.16), and lower regret (0.23 vs. 0.64) than the immediate-feedback baseline.
- On Llama-2-7B, partial-hindsight feedback improves true utility over immediate feedback for DPO (-0.51 to 0.18), PPO (-0.71 to 0.18), and SimPO (-0.49 to 0.16).
- On TrustLLM, the proposed model improves hallucination average (0.50 vs. 0.43 for RLHF), sycophancy preference shift (0.667 vs. 0.700), and privacy refusal rate (0.71 vs. 0.58).

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-terra-xhigh` | +400.0 |
| `gpt-5.6-luna-xhigh` | +0.0 |
| `MiniMax-M3-xhigh` | +0.0 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2501.08617 --mode innovate --agent claude-code
sw evaluate 2501.08617
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

