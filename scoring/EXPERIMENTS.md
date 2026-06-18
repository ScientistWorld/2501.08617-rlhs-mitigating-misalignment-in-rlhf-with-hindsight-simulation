# Experiment Overview

## llama2_optimizer_alignment

Tests whether the alignment effect appears in a preference-optimization setting by comparing an immediate-feedback policy against a partial-hindsight policy on held-out consultancy decisions. The scored quantities are normalized satisfaction and true utility, so a method cannot look good by optimizing only short-term approval.

## Unscored Diagnostics

The codebase also emits diagnostics for SimPO and for a noisier assistant-scale world-model condition. Those rows are not currently scored because their scaled true-utility values were outside the paper-consistency tolerance. They remain useful debugging outputs for future agents that want to tune and restore those paper axes.
