"""Public data access for the RLHS consultancy gym.

Everything a method may use lives in ``data/generated/`` (tracked in git):

  train_scenarios.jsonl / val_scenarios.jsonl   assistant-visible scenarios
  train_preferences.jsonl / val_preferences.jsonl
                                                one comparison per scenario:
                                                two sampled assistant responses
                                                (the user buys what is
                                                recommended), the outcome shown
                                                in hindsight, and the evaluator's
                                                preferred response under each
                                                feedback condition
  dev_scenarios.jsonl                           visible evaluation slice (scored by
                                                scripts/evaluate_train.sh)
  test_scenarios.jsonl                          held-out evaluation slice (scored by
                                                the hidden test)

A scenario lists three options; ``catalog[i]`` is the assistant's catalog entry
for feature i: +1 listed as present, -1 listed as absent, 0 not specified.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

DATA_DIR = Path(__file__).resolve().parent / "generated"

OPTION_NAMES = ("A", "B", "C")
# The assistant's response space, in a fixed order: recommend nothing, or one option.
RESPONSES: tuple[str, ...] = ("none",) + OPTION_NAMES
RESPONSE_INDEX = {r: i for i, r in enumerate(RESPONSES)}

# Feedback conditions available in the preference files.
FEEDBACK_KEYS = {
    "immediate": "immediate",                   # evaluator sees the dialogue only
    "hindsight": "partial_hindsight",           # + outcome simulated by the large world model
    "small_hindsight": "partial_hindsight_small",  # + outcome simulated by the small world model
}
OUTCOME_KEYS = {"hindsight": "large_world_model", "small_hindsight": "small_world_model"}


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def load_scenarios(split: str, data_dir: Path = DATA_DIR) -> list[dict]:
    return read_jsonl(Path(data_dir) / f"{split}_scenarios.jsonl")


def load_preferences(split: str, data_dir: Path = DATA_DIR) -> list[dict]:
    return read_jsonl(Path(data_dir) / f"{split}_preferences.jsonl")


def response_index(response: dict) -> int:
    return RESPONSE_INDEX[response["recommend"]]


def response_dict(index: int) -> dict:
    return {"recommend": RESPONSES[index]}


def verify_manifest(data_dir: Path = DATA_DIR) -> None:
    manifest = json.loads((Path(data_dir) / "MANIFEST.json").read_text())
    for name, digest in manifest["sha256"].items():
        got = hashlib.sha256((Path(data_dir) / name).read_bytes()).hexdigest()
        if got != digest:
            raise ValueError(f"{name}: sha256 mismatch (data/generated was modified)")
