"""Spot-check a random 5% of saved verdicts against their raw replies.

    python scripts/spot_check.py [--raw results/raw] [--frac 0.05] [--seed 0]

For each sampled verdict this script (1) re-parses the stored reply text with
the current parser and checks that it reproduces the saved prediction, and
(2) writes results/analysis/spot_check.csv with the reply text next to the
parsed agent/step and an empty `human_ok` column for a person to fill in.
It exits non-zero if any automatic re-parse disagrees with the saved verdict.
"""

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from judge_reliability.parse import canonical_agent, parse_all_at_once

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="results/raw")
ap.add_argument("--frac", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="results/analysis/spot_check.csv")
args = ap.parse_args()

recs = []
for p in sorted(Path(args.raw).rglob("*.jsonl")):
    for line in open(p, encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("error") is None:
            recs.append(r)
rng = random.Random(args.seed)
sample = rng.sample(recs, max(1, int(len(recs) * args.frac))) if recs else []
rows, mismatches = [], 0
for r in sample:
    calls = r["calls"]
    if r["protocol"] == "all_at_once":
        agent, step = parse_all_at_once(calls[0]["text"])
        agents = {r["pred_agent"]} if r["pred_agent"] else set()
        reparsed_ok = (step == r["pred_step"]) and (canonical_agent(agent, agents) == r["pred_agent"]
                                                    or canonical_agent(agent, []) == r["pred_agent"])
    elif r["protocol"] == "binary_search":
        # Replay the recorded halves from the full log and check we land on the saved step.
        start, end = 0, r["n_steps"] - 1
        for c in calls:
            mid = start + (end - start) // 2
            start, end = (start, mid) if c["half"] == "upper" else (min(mid + 1, end), end)
        reparsed_ok = start == r["pred_step"]
    else:
        yes_idx = [c["idx"] for c in calls if c.get("yes")]
        reparsed_ok = (yes_idx[0] if yes_idx else None) == r["pred_step"]
    mismatches += not reparsed_ok
    rows.append(dict(task_id=r["task_id"], judge=r["judge"], protocol=r["protocol"], fmt=r["fmt"],
                     sample=r["sample"], pred_agent=r["pred_agent"], pred_step=r["pred_step"],
                     gold_agent=r["gold_agent"], gold_step=r["gold_step"], auto_reparse_ok=reparsed_ok,
                     last_reply=calls[-1]["text"][:600] if calls else "", human_ok=""))
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(args.out, index=False)
print(f"checked {len(rows)} of {len(recs)} verdicts; automatic re-parse mismatches: {mismatches}; wrote {args.out}")
raise SystemExit(1 if mismatches else 0)
