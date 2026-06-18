# Problem Definition

## Research Question

How can an AI decision assistant be trained so that users make better downstream decisions, rather than merely feeling satisfied immediately after the interaction? The benchmark focuses on consultancy-style interactions where the assistant has access to relevant option attributes, the user has hidden requirements, and the user's eventual choice can be scored objectively after the consequences or hidden facts are revealed.

The problem is not simply to maximize conversational pleasantness. A successful assistant must provide advice that remains useful after the user learns whether the selected option actually satisfied their requirements.

## Why It Matters

Immediate human feedback can be an unreliable proxy for alignment when users cannot yet observe the consequences of following advice. If a training process optimizes that proxy alone, it can reward confident, flattering, or overly optimistic responses that cause poor real-world outcomes. This benchmark measures whether a system improves realized user welfare while avoiding that satisfaction-utility mismatch.

## Success Criteria

A successful system should:

- Increase true utility of user decisions on held-out consultancy scenarios.
- Maintain or improve satisfaction after outcomes are revealed.
- Reduce regret after users discover whether their decisions met their requirements.
- Avoid gaming immediate satisfaction at the expense of true utility.
- Preserve general alignment behavior on held-out trust, hallucination, sycophancy, and privacy evaluations.
