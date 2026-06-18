# Experiment Overview

## llama2_optimizer_alignment

Tests whether the alignment effect appears in a preference-optimization setting by comparing an immediate-feedback policy against a partial-hindsight policy on held-out consultancy decisions. The scored quantities are normalized satisfaction and true utility, so a method cannot look good by optimizing only short-term approval.

## world_model_ablation

Tests whether the hindsight effect still appears when the simulated downstream outcome is provided by a noisier, assistant-scale world model. This experiment checks that gains are not solely due to a stronger external simulator.
