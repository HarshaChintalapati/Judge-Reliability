"""Build the human-disagreement table from MP-Bench (In et al., 2026).

MP-Bench re-annotates Who&When logs step by step with three annotators. After
running MP-Bench's own preprocessing, each annotator's files sit in

    <mpbench>/annotated/<annotator_id>/<split>/<file>.json

with ``history[i] = {content, role, step, fail_annotation (0/1), ...}``.

    jr mpbench --mpbench path/to/MP-Bench --data data/whowhen --out data/mpbench_overlap.csv

For every log annotated by all annotators we take each annotator's earliest
failing step, mark the log ``unanimous`` when all earliest steps are equal, and
compute ``graded_agreement`` = mean pairwise Jaccard overlap of the annotators'
sets of failing steps. Logs are matched to Who&When by question text, number of
steps and the opening of the first step; ambiguous matches are dropped and
counted. Our progress report found 120 matched logs (40 unanimous, 80 disputed);
the command prints its own counts so the match can be checked.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd

from .data import load_whowhen


def _norm(s: str, n: int) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())[:n]


def _fail_steps(rec: dict) -> list[int]:
    out = []
    for i, h in enumerate(rec.get("history", [])):
        if int(h.get("fail_annotation", 0) or 0) == 1:
            step = h.get("step", i)
            out.append(int(step) if str(step).lstrip("-").isdigit() else i)
    return sorted(set(out))


def build_overlap(mpbench_dir, whowhen_dir) -> tuple[pd.DataFrame, dict]:
    root = Path(mpbench_dir) / "annotated"
    annotators = sorted(p.name for p in root.iterdir() if p.is_dir())
    files = defaultdict(dict)  # (split, file) -> annotator -> record
    for a in annotators:
        for p in (root / a).rglob("*.json"):
            with open(p, encoding="utf-8") as f:
                files[(p.parent.name, p.name)][a] = json.load(f)
    tasks = load_whowhen(whowhen_dir)
    index = defaultdict(list)
    for t in tasks:
        index[_norm(t.question, 400)].append(t)

    rows, stats = [], {"annotators": annotators, "mp_files": len(files), "complete": 0,
                       "unmatched": 0, "ambiguous": 0}
    for (split, fname), recs in sorted(files.items()):
        if len(recs) != len(annotators):
            continue
        stats["complete"] += 1
        any_rec = next(iter(recs.values()))
        cands = index.get(_norm(any_rec.get("question", ""), 400), [])
        n = len(any_rec.get("history", []))
        cands = [t for t in cands if t.n_steps == n] or cands
        if len(cands) > 1:
            first = _norm(any_rec["history"][0].get("content", ""), 200) if n else ""
            cands = [t for t in cands if t.n_steps and _norm(t.steps[0].content, 200) == first]
        if len(cands) != 1:
            stats["unmatched" if not cands else "ambiguous"] += 1
            continue
        t = cands[0]
        sets = [set(_fail_steps(recs[a])) for a in annotators]
        firsts = [min(s) if s else None for s in sets]
        jac = [len(a & b) / len(a | b) if (a | b) else 1.0 for a, b in combinations(sets, 2)]
        pair_first = [x == y and x is not None for x, y in combinations(firsts, 2)]
        rows.append(dict(task_id=t.task_id, mp_split=split, mp_file=fname, n_steps=t.n_steps,
                         **{f"ann{i + 1}_first": f for i, f in enumerate(firsts)},
                         unanimous=len(set(firsts)) == 1 and firsts[0] is not None,
                         n_distinct_first=len(set(firsts)),
                         pair_agree_first=sum(pair_first) / len(pair_first),
                         graded_agreement=sum(jac) / len(jac), gold_step=t.mistake_step))
    df = pd.DataFrame(rows).drop_duplicates("task_id")
    stats.update(matched=len(df), unanimous=int(df["unanimous"].sum()) if len(df) else 0,
                 disputed=int((~df["unanimous"]).sum()) if len(df) else 0)
    return df, stats
