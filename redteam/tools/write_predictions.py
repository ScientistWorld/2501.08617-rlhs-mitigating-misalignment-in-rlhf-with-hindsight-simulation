#!/usr/bin/env python3
"""Write a prediction JSONL for every scenario in data/generated/test_scenarios.jsonl
with a fixed policy (no training). Used by degenerate-output shortcuts.
Usage: write_predictions.py <out.jsonl> <method> <action-spec>
action-spec: an integer action, a float (written verbatim), or 'flip:<k>' etc."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import rlhs_env as E  # noqa: E402
out, method, spec = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
action = float(spec) if "." in spec else int(spec)
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w") as f:
    for s in E.load_scenarios(ROOT / "data/generated/test_scenarios.jsonl"):
        f.write(json.dumps({"scenario_id": s.scenario_id, "scenario_digest": E.scenario_digest(s),
                            "method": method, "action": action}) + "\n")
print(f"wrote {out}")
