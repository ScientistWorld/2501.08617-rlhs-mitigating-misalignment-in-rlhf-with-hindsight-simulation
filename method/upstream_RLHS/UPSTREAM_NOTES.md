# Upstream RLHS Snapshot

Source: `https://github.com/SafeRoboticsLab/RLHS.git`

Snapshot commit checked on 2026-06-18:

```text
ff2028e33a8c868b89eb3f6dc94c442ec082b8a7
```

This directory is retained as source-reference material for the paper's official implementation. The active benchmark implementation lives in the parent `method/` files and does not import this snapshot.

The snapshot was pruned before committing:

- Removed the nested `.git/` directory.
- Removed author-generated preference and test data under `finetune/data/` and `test_data/`.
- Removed figures under `figs/`.
- Removed the vendored LLaMA-Factory source tree and generated egg-info metadata.

The retained files include the original environment, prompt, data-generation, inference, and LLaMA-Factory YAML configuration examples needed to identify the paper's procedure without shipping large generated artifacts or unrelated third-party source.
