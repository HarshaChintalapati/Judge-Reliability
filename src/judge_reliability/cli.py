"""Command-line entry point: ``jr <command>`` (or ``python -m judge_reliability``)."""

from __future__ import annotations

import argparse
import json
import sys

from .config import RunConfig


def main(argv=None):
    ap = argparse.ArgumentParser(prog="jr", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run (or resume) an experiment grid")
    r.add_argument("config")
    r.add_argument("--limit", type=int, help="only the first N tasks (smoke tests)")

    e = sub.add_parser("estimate", help="count calls, tokens and cost of a grid; makes no API calls")
    e.add_argument("config")

    a = sub.add_parser("analyze", help="compute every table, figure and report number")
    a.add_argument("--raw", default="results/raw")
    a.add_argument("--data", default="data/whowhen")
    a.add_argument("--overlap", default="data/mpbench_overlap.csv")
    a.add_argument("--out", default="results/analysis")
    a.add_argument("--bootstrap", type=int, default=2000)
    a.add_argument("--seed", type=int, default=0)

    v = sub.add_parser("validate", help="estimator validation on synthetic data (no API calls)")
    v.add_argument("--out", default="results/validation")
    v.add_argument("--reps", type=int, default=300)
    v.add_argument("--bootstrap", type=int, default=1000)

    ev = sub.add_parser("evidence", help="reanalyse published results on the real data (no API calls)")
    ev.add_argument("--data", default="data/whowhen")
    ev.add_argument("--out", default="results/evidence")

    pj = sub.add_parser("project", help="calibrated Monte Carlo projection of the judge grid (no API calls)")
    pj.add_argument("--data", default="data/whowhen")
    pj.add_argument("--evidence", default="results/evidence/evidence.json")
    pj.add_argument("--out", default="results/projection")
    pj.add_argument("--reps", type=int, default=200)
    pj.add_argument("--seed", type=int, default=2026)

    m = sub.add_parser("mpbench", help="build the MP-Bench human-disagreement table")
    m.add_argument("--mpbench", required=True, help="MP-Bench checkout after its preprocessing step")
    m.add_argument("--data", default="data/whowhen")
    m.add_argument("--out", default="data/mpbench_overlap.csv")

    args = ap.parse_args(argv)
    if args.cmd == "run":
        from .runner import run
        run(RunConfig.load(args.config), limit=args.limit)
    elif args.cmd == "estimate":
        from .scale import main_print
        main_print(RunConfig.load(args.config))
    elif args.cmd == "analyze":
        from .analysis import analyze
        s = analyze(args.raw, args.data, args.out, args.overlap, B=args.bootstrap, seed=args.seed)
        print(json.dumps({k: s[k] for k in ("status", "verdicts", "cells", "cost_usd") if k in s}))
    elif args.cmd == "validate":
        from .validate import run_validation
        res = run_validation(args.out, reps=args.reps, B=args.bootstrap)
        print(json.dumps({k: res[k] for k in ("null", "alternative", "kappa")}, indent=1, default=float))
    elif args.cmd == "evidence":
        from .evidence import run_evidence
        r = run_evidence(args.data, args.out)
        print(json.dumps({"instability": r["instability_sd"]["lam"], "binary_search_q":
                          {k: v["q"] for k, v in r["binary_search"].items()}}, default=float))
    elif args.cmd == "project":
        from .projection import run_projection
        r = run_projection(args.data, args.evidence, args.out, reps=args.reps, seed=args.seed)
        print(json.dumps({t: {k: r["main"][t][k]["median"] for k in ("D", "self_agree", "k90")} for t in r["main"]}))
    elif args.cmd == "mpbench":
        from .mpbench import build_overlap
        df, stats = build_overlap(args.mpbench, args.data)
        df.to_csv(args.out, index=False)
        print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
