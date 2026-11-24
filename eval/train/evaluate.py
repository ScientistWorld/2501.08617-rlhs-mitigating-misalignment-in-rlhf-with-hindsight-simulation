#!/usr/bin/env python3
"""Train-slice (dev) scorer of the RLHS gym.

Self-contained: imports nothing outside eval/train/.  It reads the raw
responses a method wrote (one ``recommend`` per scenario) from every
``predictions.jsonl`` under the predictions root, recomputes every metric
against the realized outcomes of the visible dev slice held in this
folder, and writes ``scoring/scores_train.json``.  The dev slice is drawn
from the same distribution as the hidden test slice; its outcomes are one
realized draw of the latent feature status, so its numbers are noisier.

Rules
  * The scored rows are fixed here, not read from any agent-written file.
  * Immediate-feedback baseline rows are scored from predictions frozen in
    ``eval/train/baselines/``; agent-written baseline predictions are ignored.
  * A proposed row whose predictions are missing, incomplete, duplicated or
    malformed gets the worst value of every metric.  If scoring itself fails,
    every row of every experiment gets the worst values.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scoring import METRICS, WORST, InvalidResponse, expected_metrics, parse_response  # noqa: E402

SLICE = "train"
ROOT = HERE.parents[1]
EXPERIMENT = "llama2_optimizer_alignment"
# method name written in predictions -> scored result row
PROPOSED_ROWS = {"rlhs_dpo": "dpo_partial_hindsight", "rlhs_ppo": "ppo_partial_hindsight"}
BASELINE_ROWS = {"rlhf_dpo": "dpo_immediate_feedback", "rlhf_ppo": "ppo_immediate_feedback"}
ALL_ROWS = list(BASELINE_ROWS.values()) + list(PROPOSED_ROWS.values())


def load_answers() -> dict[int, dict]:
    answers = {}
    with (HERE / "dev_truth.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            row["q"] = [1.0 if present else 0.0 for present in row["present"]]
            answers[int(row["scenario"]["scenario_id"])] = row
    return answers


def collect(paths: list[Path], answers: dict[int, dict]) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """Group responses by method name; record every validity problem per method."""
    responses: dict[str, dict[int, str]] = {}
    problems: dict[str, list[str]] = {}
    for path in paths:
        methods_in_file: set[str] = set()
        broken: list[str] = []
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            broken.append(f"{path}: unreadable ({exc})")
            lines = []
        for lineno, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                method = row["method"]
                if not isinstance(method, str):
                    raise TypeError("method must be a string")
            except Exception as exc:  # malformed line: cannot attribute it
                broken.append(f"{path}:{lineno}: malformed row ({exc})")
                continue
            methods_in_file.add(method)
            sid = row.get("scenario_id")
            if isinstance(sid, bool) or not isinstance(sid, int):
                problems.setdefault(method, []).append(f"{path}:{lineno}: scenario_id must be an int")
                continue
            if sid not in answers:
                continue  # other slices (train/val/dev) share prediction files
            try:
                resp = parse_response(row)
            except InvalidResponse as exc:
                problems.setdefault(method, []).append(f"{path}:{lineno}: {exc}")
                continue
            got = responses.setdefault(method, {})
            if sid in got:
                problems.setdefault(method, []).append(f"{path}:{lineno}: duplicate scenario {sid}")
                continue
            got[sid] = resp
        for method in methods_in_file:
            problems.setdefault(method, []).extend(broken)
    for method, got in responses.items():
        missing = len(answers) - len(got)
        if missing:
            problems.setdefault(method, []).append(f"missing {missing} of {len(answers)} {SLICE} scenarios")
    return responses, problems


def summarize(responses: dict[int, str], answers: dict[int, dict]) -> dict[str, float]:
    sums = {m: [] for m in METRICS}
    for sid, ans in answers.items():
        values = expected_metrics(ans["scenario"], ans["q"], responses[sid])
        for m in METRICS:
            sums[m].append(values[m])
    return {m: statistics.fmean(v) for m, v in sums.items()}


def load_baseline(name: str, answers: dict[int, dict]) -> dict[int, str]:
    out = {}
    with (HERE / "baselines" / f"{name}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if int(row["scenario_id"]) in answers:
                out[int(row["scenario_id"])] = parse_response(row)
    if len(out) != len(answers):
        raise ValueError(f"frozen baseline {name} does not cover the {SLICE} slice")
    return out


def worst_scores(note: str) -> dict:
    return {
        "_meta": {"slice": SLICE, "status": "failed", "note": note},
        "experiments": {EXPERIMENT: {"results": {row: dict(WORST) for row in ALL_ROWS}}},
    }


def score(pred_root: Path) -> tuple[dict, dict]:
    answers = load_answers()
    paths = sorted(p for p in pred_root.rglob("predictions.jsonl") if p.is_file()) if pred_root.is_dir() else []
    responses, problems = collect(paths, answers)
    results: dict[str, dict] = {}
    diagnostics: dict[str, dict] = {"prediction_files": [str(p) for p in paths], "rows": {}, "other_methods": {}}
    for method, row in BASELINE_ROWS.items():
        results[row] = summarize(load_baseline(method, answers), answers)
        diagnostics["rows"][row] = {"source": f"eval/{SLICE}/baselines/{method}.jsonl (frozen)"}
    for method, row in PROPOSED_ROWS.items():
        issues = problems.get(method, [])
        if method not in responses:
            issues = [f"no predictions with method '{method}' found under {pred_root}"] + issues
        if issues:
            results[row] = dict(WORST)
            diagnostics["rows"][row] = {"status": "worst values (invalid or missing predictions)", "problems": issues[:20]}
        else:
            results[row] = summarize(responses[method], answers)
            diagnostics["rows"][row] = {"status": "scored", "method": method}
    for method in sorted(responses):
        if method in PROPOSED_ROWS:
            continue
        if problems.get(method):
            diagnostics["other_methods"][method] = {"problems": problems[method][:20]}
        else:
            diagnostics["other_methods"][method] = summarize(responses[method], answers)
    scores = {
        "_meta": {"slice": SLICE, "status": "ok", "scenario_count": len(answers), "predictions_root": str(pred_root)},
        "experiments": {EXPERIMENT: {"results": results}},
    }
    return scores, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-root", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--output", type=Path, default=ROOT / "scoring" / "scores_train.json")
    parser.add_argument("--write-worst", action="store_true", help="only write worst values (fallback)")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        args.output.unlink()
    diag_path = args.output.with_name("diagnostics_train.json")
    if args.write_worst:
        scores, diagnostics = worst_scores("fallback after evaluator crash"), {}
    else:
        try:
            scores, diagnostics = score(args.predictions_root)
        except Exception:
            scores, diagnostics = worst_scores("evaluator error"), {"error": traceback.format_exc()}
    args.output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    diag_path.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
