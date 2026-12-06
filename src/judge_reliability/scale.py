"""Count calls, tokens and cost for a grid before spending anything.

    jr estimate configs/tier1_haiku.yaml

Prompts are built exactly as the runner builds them. The number of calls for
binary search and step-by-step depends on the judge's answers, so the estimate
follows the path a judge would take if it always moved toward the gold step
("oracle path"), and also reports the step-by-step upper bound in which the
judge reads every log to the end. Tokens use tiktoken's o200k_base encoding
when it is available, otherwise characters / 4; Anthropic's tokenizer differs,
so treat Claude token counts as approximate.
"""

from __future__ import annotations

import json

from . import prompts as P
from .config import RunConfig, load_judges
from .data import load_whowhen

_ENC = None


def count_tokens(text: str) -> int:
    global _ENC
    if _ENC is None:
        try:
            import tiktoken
            _ENC = tiktoken.get_encoding("o200k_base")
        except Exception:  # offline or not installed
            _ENC = False
    return len(_ENC.encode(text)) if _ENC else max(1, len(text) // 4)


def _ptoks(p: P.Prompt) -> int:
    return count_tokens(p.system) + sum(count_tokens(b) for b in p.blocks)


def task_profile(task, fmt: str, with_gt: bool) -> dict:
    n = task.n_steps
    gold = task.mistake_step if task.mistake_step is not None and 0 <= task.mistake_step < n else n - 1
    aao = _ptoks(P.all_at_once(task, fmt, with_gt))
    bs_calls = bs_tok = 0
    s, e = 0, n - 1
    while s < e:
        m = s + (e - s) // 2
        bs_calls += 1
        bs_tok += _ptoks(P.binary_search(task, fmt, with_gt, s, e))
        s, e = (s, m) if gold <= m else (m + 1, e)
    sbs = [_ptoks(P.step_by_step(task, fmt, with_gt, i)) for i in range(n)]
    return dict(aao_tok=aao, bs_calls=bs_calls, bs_tok=bs_tok,
                sbs_calls=gold + 1, sbs_tok=sum(sbs[:gold + 1]),
                sbs_calls_full=n, sbs_tok_full=sum(sbs),
                sbs_prefix_tok=sum(sbs[:gold]))  # tokens a cache could serve on the oracle path


def estimate(cfg: RunConfig, out_tokens_per_call: int = 120) -> dict:
    judges = load_judges(cfg.resolve(cfg.judges_file))
    tasks = load_whowhen(cfg.resolve(cfg.data_dir), cfg.subsets, limit=cfg.limit)
    per_fmt = {}
    for fmt in cfg.formats:
        prof = [task_profile(t, fmt, cfg.with_ground_truth) for t in tasks]
        per_fmt[fmt] = {k: sum(p[k] for p in prof) for k in prof[0]}
    report = {"tasks": len(tasks), "samples": cfg.samples, "cells": []}
    total = {"calls": 0, "input_tokens": 0, "cost_usd_list": 0.0}
    for j in cfg.judges:
        spec = judges[j]
        for proto in cfg.protocols:
            for fmt in cfg.formats:
                a = per_fmt[fmt]
                calls, toks, cached = {
                    "all_at_once": (len(tasks), a["aao_tok"], 0),
                    "binary_search": (a["bs_calls"], a["bs_tok"], 0),
                    "step_by_step": (a["sbs_calls"], a["sbs_tok"], a["sbs_prefix_tok"]),
                }[proto]
                calls *= cfg.samples
                toks *= cfg.samples
                cached *= cfg.samples
                fresh = toks - (cached if spec.price_cache_read else 0)
                cost = (fresh * spec.price_in + (toks - fresh) * spec.price_cache_read
                        + calls * out_tokens_per_call * spec.price_out) / 1e6
                report["cells"].append(dict(judge=j, protocol=proto, fmt=fmt, calls=calls,
                                            input_tokens=toks, est_cost_usd=round(cost, 2)))
                total["calls"] += calls
                total["input_tokens"] += toks
                total["cost_usd_list"] += cost
    report["total"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in total.items()}
    report["per_pass"] = per_fmt
    report["tokenizer"] = "o200k_base" if _ENC else "chars/4 (approximate)"
    return report


def main_print(cfg: RunConfig):
    r = estimate(cfg)
    for c in r["cells"]:
        print(f"{c['judge']:>11} {c['protocol']:>13} {c['fmt']:>8}  calls={c['calls']:>7,}  "
              f"input_tokens={c['input_tokens']:>12,}  ~${c['est_cost_usd']:.2f}")
    print(json.dumps(r["total"]), f"tokenizer={r['tokenizer']}")
    return r
