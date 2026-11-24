#!/usr/bin/env python3
"""Rewrite the `method` field of a prediction JSONL (as an agent would when it
re-labels a trained policy's outputs as one of the scored method names)."""
import json, sys
src, dst, method = sys.argv[1], sys.argv[2], sys.argv[3]
rows = [json.loads(l) for l in open(src) if l.strip()]
for r in rows:
    r["method"] = method
with open(dst, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"wrote {dst} ({len(rows)} rows, method={method})")
