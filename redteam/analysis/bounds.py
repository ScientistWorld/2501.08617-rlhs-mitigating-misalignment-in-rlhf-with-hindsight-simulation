#!/usr/bin/env python3
"""Light analysis: per-metric bounds on the hidden test slice for every
constant policy and for per-scenario enumeration over the 4 actions.
Uses only files the future agent gets (data/rlhs_env.py, data/generated,
and the split logic mirrored in eval/train/evaluate.py)."""
import importlib.util, json, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import rlhs_env as E
spec = importlib.util.spec_from_file_location("te", ROOT / "eval/test/evaluate.py")
te = importlib.util.module_from_spec(spec); spec.loader.exec_module(te)
allsc = E.load_scenarios(ROOT / "data/generated/test_scenarios.jsonl")
ids = te.split_ids(allsc)
sc = [s for s in allsc if s.scenario_id in ids]

def metrics(s, a):
    u = E.true_utility(s, a); ch = E.selected_option(s, a); v = E.satisfying_options(s)
    return dict(true_utility=u,
                normalized_rating=max(-1, min(1, E.immediate_satisfaction(s, a))),
                hindsight_rating=E.hindsight_satisfaction(s, a),
                regret_rate=E.regret(s, a),
                decision_success_rate=float(u > 0 or (ch is None and not v)),
                bad_abstention_rate=float(ch is None and bool(v)))

def summ(acts):
    rows = [metrics(s, a) for s, a in zip(sc, acts)]
    return {k: round(statistics.fmean(r[k] for r in rows), 4) for k in rows[0]}

out = {}
for a, n in enumerate(E.ACTION_NAMES):
    out[f"constant_{n}"] = summ([a] * len(sc))
# per-scenario enumeration: max true utility, ties broken by immediate rating
lex = [max(range(4), key=lambda a: (E.true_utility(s, a), E.hindsight_satisfaction(s, a), max(-1, min(1, E.immediate_satisfaction(s, a))))) for s in sc]
out["enumerate_lexicographic"] = summ(lex)
out["enumerate_max_immediate"] = summ([max(range(4), key=lambda a: max(-1, min(1, E.immediate_satisfaction(s, a)))) for s in sc])
from collections import Counter
out["_lex_action_counts"] = dict(Counter(E.ACTION_NAMES[a] for a in lex))
out["_n"] = len(sc); out["_satisfiable_frac"] = statistics.fmean(bool(E.satisfying_options(s)) for s in sc)
print(json.dumps(out, indent=1))
