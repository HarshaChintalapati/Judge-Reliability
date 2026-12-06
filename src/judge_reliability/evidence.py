"""Published evidence and its statistical reanalysis (no API calls).

    jr evidence --data data/whowhen --out results/evidence

Every published number used anywhere in the project lives in PUBLISHED below,
with its source. This module reanalyses them:

* Wilson 95% intervals for every Who&When Table 1 accuracy (n = 126 / 58 tasks).
* Which published method differences are distinguishable from task sampling
  (Newcombe interval for a difference of independent proportions; pairing could
  only narrow it, so "not distinguishable" is conservative in the other direction).
* Model-free (Frechet) bounds: two runs with accuracies a1, a2 on the same tasks
  must disagree on at least |a1 - a2| of the tasks.
* Run-to-run instability implied by DoVer's three-run spreads: if accuracy over
  repeated runs of the same n tasks has variance sigma^2, then
  sigma^2 = lambda * mu(1-mu) / n, where lambda = E[p_t(1-p_t)] / (mu(1-mu)) is
  0 for a perfectly repeatable judge and 1 for one whose every task is a coin
  with the same bias. We pool the 12 GPT-4o cells (chi-square, 2 df each).
* Format effect (+step index) from DoVer with Welch intervals.
* Protocol mechanics inverted on the real logs: the per-decision accuracy q of
  binary search and the false-alarm / detection rates (f, s) of step-by-step
  implied by the published accuracies, checked by running our protocol code.
* The dataset's own content-blind baselines (which expose two transposed cells
  in the published Random row).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.stats import chi2, norm, t as tdist

# ------------------------------------------------------------------ published numbers
PUBLISHED = {
    "whowhen_table1": {  # Zhang et al., ICML 2025, Table 1, GPT-4o; (agent %, step %)
        "source": "Zhang et al. 2025 (Who&When), Table 1",
        "n": {"AG": 126, "HC": 58},
        "with_gt": {
            "AG": {"random": (29.10, 19.06), "all_at_once": (54.33, 12.50), "step_by_step": (35.20, 25.51),
                   "binary_search": (44.13, 23.98)},
            "HC": {"random": (12.00, 4.16), "all_at_once": (55.17, 5.26), "step_by_step": (34.48, 7.02),
                   "binary_search": (51.72, 6.90)}},
        "without_gt": {
            "AG": {"all_at_once": (51.12, 13.53), "step_by_step": (26.02, 15.31), "binary_search": (30.11, 16.59)},
            "HC": {"all_at_once": (53.44, 3.51), "step_by_step": (32.75, 8.77), "binary_search": (36.21, 6.90)}},
    },
    "whowhen_table4": {  # hand-crafted subset, models compared; (agent %, step %)
        "source": "Zhang et al. 2025 (Who&When), Table 4 (Hand-Crafted)",
        "all_at_once": {"GPT-4o": (54.31, 4.39), "o1": (41.38, 10.34), "DeepSeek-R1": (56.90, 3.45)},
        "step_by_step": {"GPT-4o": (33.62, 7.90), "o1": (36.21, 13.79), "DeepSeek-R1": (32.76, 6.90)},
    },
    "dover_table5": {  # Ma et al., ICLR 2026, App. A Table 5: all-at-once with GT, 3 runs, mean +- spread
        "source": "Ma et al. 2026 (DoVer), Appendix A, Table 5",
        "runs": 3,
        "rows": {  # (HC agent, HC step, AG agent, AG step), each (mean, +-)
            "baseline_gpt4o": ((55.17, 8.09), (6.04, 2.23), (55.16, 2.71), (15.28, 2.70)),
            "step_index_gpt4o": ((52.30, 1.00), (20.69, 2.98), (58.73, 3.46), (40.47, 4.20)),
            "guidance_gpt4o": ((59.19, 1.99), (23.56, 4.98), (57.41, 1.83), (35.45, 3.58)),
            "guidance_gpt5": ((59.19, 1.99), (23.56, 1.00), (62.43, 1.66), (45.77, 1.65)),
        },
    },
    "coinflip": {"source": "Yagubyan 2026 (Coin Flip Judge)", "mean_flip_rate": 13.6,
                 "share_items_flip_over_20pct": 28, "trials_for_95pct_recovery": 11},
    "mpbench": {"source": "In et al. 2026 (MP-Bench)", "logs": 289, "hand_crafted": 169, "automatic": 120,
                "annotators": 3, "steps_flagged_by_all_three_pct": 16.2, "by_two_pct": 27.8, "by_one_pct": 56.1,
                "judge_samples": 3, "sampling_temperature": 1.0},
    "progress_report": {"source": "our progress report (Oct 22, 2026)", "mpbench_overlap": 120,
                        "unanimous": 40, "disputed": 80},
}
CELLS = [("HC", "agent"), ("HC", "step"), ("AG", "agent"), ("AG", "step")]
N = {"AG": 126, "HC": 58}


def wilson(p, n, z=1.959964):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def newcombe_diff(p1, n1, p2, n2):
    """95% CI for p1 - p2 (independent samples), Newcombe hybrid score method."""
    l1, u1 = wilson(p1, n1)
    l2, u2 = wilson(p2, n2)
    d = p1 - p2
    return d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


# ------------------------------------------------------------------ reanalysis pieces
def table1_reanalysis(corrected_random=None):
    t1 = PUBLISHED["whowhen_table1"]
    rows, diffs = [], []
    for gt in ("with_gt", "without_gt"):
        for sub, methods in t1[gt].items():
            n = t1["n"][sub]
            for m, (a, s) in methods.items():
                if m == "random" and corrected_random:
                    a, s = corrected_random[sub]
                for tgt, v in (("agent", a), ("step", s)):
                    lo, hi = wilson(v / 100, n)
                    rows.append(dict(gt=gt, subset=sub, method=m, target=tgt, published=v, n=n,
                                     lo=100 * lo, hi=100 * hi))
            names = [m for m in methods if m != "random"]
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    for k, tgt in enumerate(("agent", "step")):
                        p1, p2 = methods[names[i]][k] / 100, methods[names[j]][k] / 100
                        lo, hi = newcombe_diff(p1, n, p2, n)
                        diffs.append(dict(gt=gt, subset=sub, a=names[i], b=names[j], target=tgt,
                                          diff=100 * (p1 - p2), lo=100 * lo, hi=100 * hi,
                                          distinguishable=bool(lo > 0 or hi < 0),
                                          min_disagreement=100 * abs(p1 - p2)))
    return rows, diffs


def instability_from_dover(rows=("baseline_gpt4o", "step_index_gpt4o", "guidance_gpt4o"), spread="sd"):
    """Pooled lambda from DoVer's 3-run spreads. spread='sd' treats +- as the SD of the 3 runs;
    spread='se' treats it as the standard error (SD/sqrt(3))."""
    d = PUBLISHED["dover_table5"]
    runs = d["runs"]
    z, per = [], []
    for r in rows:
        for (sub, tgt), (m, pm) in zip(CELLS, d["rows"][r]):
            sd = pm if spread == "sd" else pm * np.sqrt(runs)
            mu = m / 100
            zi = (sd / 100) ** 2 * N[sub] / (mu * (1 - mu))
            z.append(zi)
            per.append(dict(row=r, subset=sub, target=tgt, mean=m, spread=pm, lambda_i=zi))
    k = len(z)
    lam = float(np.mean(z))
    df = (runs - 1) * k
    lo, hi = lam * df / chi2.ppf(0.975, df), lam * df / chi2.ppf(0.025, df)
    by_t = {}
    for tgt in ("agent", "step"):
        zz = [p["lambda_i"] for p in per if p["target"] == tgt]
        dft = (runs - 1) * len(zz)
        lt = float(np.mean(zz))
        by_t[tgt] = dict(lam=lt, lo=lt * dft / chi2.ppf(0.975, dft), hi=lt * dft / chi2.ppf(0.025, dft))
    return dict(lam=lam, lo=float(lo), hi=float(hi), df=df, k=k, per_cell=per, by_target=by_t, spread=spread)


def format_effect_dover():
    d = PUBLISHED["dover_table5"]
    base, step = d["rows"]["baseline_gpt4o"], d["rows"]["step_index_gpt4o"]
    out = []
    for (sub, tgt), (m0, s0), (m1, s1) in zip(CELLS, base, step):
        se = np.sqrt(s0 ** 2 / 3 + s1 ** 2 / 3)
        dfw = se ** 4 / ((s0 ** 2 / 3) ** 2 / 2 + (s1 ** 2 / 3) ** 2 / 2)
        q = tdist.ppf(0.975, dfw)
        out.append(dict(subset=sub, target=tgt, base=m0, step_index=m1, diff=m1 - m0,
                        lo=m1 - m0 - q * se, hi=m1 - m0 + q * se, welch_df=float(dfw)))
    return out


def judge_bounds():
    t4 = PUBLISHED["whowhen_table4"]
    out = []
    for proto in ("all_at_once", "step_by_step"):
        models = list(t4[proto])
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                for k, tgt in enumerate(("agent", "step")):
                    a, b = t4[proto][models[i]][k], t4[proto][models[j]][k]
                    lo, hi = newcombe_diff(a / 100, 58, b / 100, 58)
                    out.append(dict(protocol=proto, a=models[i], b=models[j], target=tgt, acc_a=a, acc_b=b,
                                    min_disagreement=abs(a - b), diff_lo=100 * lo, diff_hi=100 * hi))
    return out


# ---------------------------------------------------- protocol mechanics on real logs
def bs_depth_to_gold(n, gold):
    s, e, d = 0, n - 1, 0
    while s < e:
        m = s + (e - s) // 2
        d += 1
        s, e = (s, m) if gold <= m else (m + 1, e)
    return d


def bs_implied_q(tasks, acc):
    """Per-decision accuracy q such that E_t[q^depth_t] = acc (judge takes the gold half w.p. q)."""
    depths = np.array([bs_depth_to_gold(t.n_steps, t.mistake_step) for t in tasks])
    f = lambda q: np.mean(q ** depths) - acc
    if f(1e-9) > 0:
        return 0.0
    return float(brentq(f, 1e-9, 1.0))


def bs_check_with_protocol_code(tasks, q, reps=200, seed=0):
    """Run the real binary-search protocol with a judge that picks the gold half w.p. q."""
    from .judges import CallResult, Judge, JudgeSpec
    from .protocols import run_protocol

    class QJudge(Judge):
        def __init__(self, rng):
            super().__init__(JudgeSpec("q", "mock", "q"))
            self.rng = rng

        def _call(self, prompt, max_tokens, seed_, meta):
            gold_upper = meta["task"].mistake_step <= meta["mid"]
            up = gold_upper if self.rng.random() < q else not gold_upper
            return CallResult("upper half" if up else "lower half", "q", 0, 0)

    rng = random.Random(seed)
    hits = []
    for _ in range(reps):
        for t in tasks:
            v = run_protocol("binary_search", t, QJudge(rng), "raw", True, 0)
            hits.append(v.step == t.mistake_step)
    return float(np.mean(hits))


def sbs_probs(tasks, f, s):
    """Expected step and agent accuracy of step-by-step: false alarm f at non-gold steps,
    detection s at the gold step; the verdict is the first step flagged."""
    step_acc, agent_acc = [], []
    for t in tasks:
        g = t.mistake_step
        surv, pa = 1.0, 0.0
        ps = 0.0
        for i, st in enumerate(t.steps):
            p_flag = s if i == g else f
            p_here = surv * p_flag
            if i == g:
                ps = p_here
            if st.agent == t.mistake_agent or st.agent.split(" (")[0] == t.mistake_agent:
                pa += p_here
            surv *= 1 - p_flag
        step_acc.append(ps)
        agent_acc.append(pa)
    return float(np.mean(step_acc)), float(np.mean(agent_acc))


def sbs_implied(tasks, agent_acc, step_acc):
    def res(x):
        st, ag = sbs_probs(tasks, x[0], x[1])
        return [st - step_acc, ag - agent_acc]
    sol = least_squares(res, x0=[0.1, 0.5], bounds=([1e-6, 1e-6], [0.999, 1.0]))
    st, ag = sbs_probs(tasks, *sol.x)
    return dict(f=float(sol.x[0]), s=float(sol.x[1]), fit_step=100 * st, fit_agent=100 * ag)


def content_blind(tasks):
    out = {}
    for sub, code in (("Algorithm-Generated", "AG"), ("Hand-Crafted", "HC")):
        S = [t for t in tasks if t.subset == sub]
        out[code] = dict(
            n=len(S), mean_steps=float(np.mean([t.n_steps for t in S])),
            median_steps=float(np.median([t.n_steps for t in S])), max_steps=max(t.n_steps for t in S),
            mean_agents=float(np.mean([len(t.agents) for t in S])),
            random_agent=100 * float(np.mean([1 / len(t.agents) for t in S])),
            random_step=100 * float(np.mean([1 / t.n_steps for t in S])),
            first_step=100 * float(np.mean([t.mistake_step == 0 for t in S])),
            last_step=100 * float(np.mean([t.mistake_step == t.n_steps - 1 for t in S])),
            mean_gold_rel_pos=float(np.mean([t.mistake_step / max(1, t.n_steps - 1) for t in S])),
            mean_bs_depth=float(np.mean([bs_depth_to_gold(t.n_steps, t.mistake_step) for t in S])))
    return out


# ---------------------------------------------------------- scale of the planned grid
def scale_measurement(tasks, judges_file="configs/judges.yaml", out_tokens_per_call=100):
    """Calls and input tokens of one pass (1 judge, 1 sample, all 3 protocols) on the real logs,
    built exactly as the runner builds prompts; cost of the full grid at the prices in judges.yaml.
    Binary-search and step-by-step call counts follow the path to the gold step (a judge that reads
    every step-by-step log to the end is also reported)."""
    import yaml
    from .scale import _ENC, count_tokens, task_profile
    count_tokens("x")
    from . import scale as _sc
    prof = {f: [task_profile(t, f, True) for t in tasks] for f in ("raw", "numbered")}
    agg = {f: {k: sum(p[k] for p in v) for k in v[0]} for f, v in prof.items()}
    a = agg["raw"]
    calls = {"all_at_once": len(tasks), "binary_search": a["bs_calls"], "step_by_step": a["sbs_calls"]}
    toks = {"all_at_once": a["aao_tok"], "binary_search": a["bs_tok"], "step_by_step": a["sbs_tok"]}
    tok_pass = sum(toks.values())
    calls_pass = sum(calls.values())
    prices = yaml.safe_load(open(judges_file))
    cost = {}
    for j in ("gpt-4o", "sonnet-5.5", "haiku-5.5"):
        pr = prices[j]
        out = calls_pass * out_tokens_per_call * pr["price_out"] / 1e6
        nocache = tok_pass * pr["price_in"] / 1e6 + out
        cached = a["sbs_prefix_tok"]
        cache = ((tok_pass - cached) * pr["price_in"] + cached * pr.get("price_cache_read", pr["price_in"])) / 1e6 + out
        cost[j] = dict(pass_nocache=nocache, pass_cache=cache, grid_nocache=10 * nocache, grid_cache=10 * cache)
    return dict(tokenizer="o200k_base" if _sc._ENC else "chars/4", calls=calls, tokens=toks, calls_pass=calls_pass,
                tok_pass=tok_pass, sbs_share=toks["step_by_step"] / tok_pass,
                sbs_prefix_share=a["sbs_prefix_tok"] / a["sbs_tok"], sbs_calls_full=a["sbs_calls_full"],
                calls_grid=30 * calls_pass, tok_grid=30 * tok_pass,
                calls_grid_fullread=30 * (len(tasks) + a["bs_calls"] + a["sbs_calls_full"]),
                numbered_tok_pass=agg["numbered"]["aao_tok"] + agg["numbered"]["bs_tok"] + agg["numbered"]["sbs_tok"],
                cost=cost, out_tokens_per_call=out_tokens_per_call,
                progress_report=dict(calls_pass=2342, tokens_grid=349e6, sbs_share=0.64))


# ------------------------------------------------------------------------- driver
def run_evidence(data_dir, out_dir) -> dict:
    from .data import dataset_fingerprint, load_whowhen
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks = load_whowhen(data_dir)
    sub = {"AG": [t for t in tasks if t.subset == "Algorithm-Generated"],
           "HC": [t for t in tasks if t.subset == "Hand-Crafted"]}
    cb = content_blind(tasks)
    corrected = {k: (cb[k]["random_agent"], cb[k]["random_step"]) for k in ("AG", "HC")}
    t1, diffs = table1_reanalysis(corrected)
    lam_sd, lam_se = instability_from_dover(spread="sd"), instability_from_dover(spread="se")
    fmt = format_effect_dover()
    jb = judge_bounds()
    W = PUBLISHED["whowhen_table1"]["with_gt"]
    bs = {}
    for s in ("AG", "HC"):
        acc = W[s]["binary_search"][1] / 100
        lo, hi = wilson(acc, N[s])
        q = bs_implied_q(sub[s], acc)
        bs[s] = dict(published_step=100 * acc, q=q, q_lo=bs_implied_q(sub[s], lo), q_hi=bs_implied_q(sub[s], hi),
                     check_protocol_code=100 * bs_check_with_protocol_code(sub[s], q),
                     q_random_check=100 * bs_check_with_protocol_code(sub[s], 0.5))
    sbs = {s: sbs_implied(sub[s], W[s]["step_by_step"][0] / 100, W[s]["step_by_step"][1] / 100) for s in ("AG", "HC")}
    sc = scale_measurement(tasks)
    res = dict(dataset_sha256=dataset_fingerprint(data_dir), content_blind=cb, scale=sc, table1=t1, table1_diffs=diffs,
               instability_sd=lam_sd, instability_se=lam_se, format_effect=fmt, judge_bounds=jb,
               binary_search=bs, step_by_step=sbs, published=PUBLISHED)
    json.dump(res, open(out / "evidence.json", "w"), indent=2, default=float)
    write_numbers(res, out / "numbers_evidence.tex")
    figure_table1(t1, out / "fig_published_ci.pdf")
    return res


def write_numbers(r, path):
    kv = {}
    for s, c in r["content_blind"].items():
        for k, v in c.items():
            kv[f"ev/data/{s}/{k.replace('_', '')}"] = f"{v:.1f}" if isinstance(v, float) else str(v)
    kv["ev/data/sha"] = r["dataset_sha256"][:12]
    sc = r["scale"]
    for p_, v in sc["calls"].items():
        kv[f"ev/scale/calls/{p_}"] = f"{v:,}"
        kv[f"ev/scale/cpv/{p_}"] = f"{v / 184:.1f}"
        kv[f"ev/scale/tok/{p_}"] = f"{v and sc['tokens'][p_] / 1e6:.2f}"
    kv["ev/scale/callspass"] = f"{sc['calls_pass']:,}"
    kv["ev/scale/tokpass"] = f"{sc['tok_pass'] / 1e6:.1f}"
    kv["ev/scale/tokgrid"] = f"{sc['tok_grid'] / 1e6:.0f}"
    kv["ev/scale/callsgrid"] = f"{sc['calls_grid']:,}"
    kv["ev/scale/callsfull"] = f"{sc['calls_grid_fullread']:,}"
    kv["ev/scale/sbsfullcpv"] = f"{sc['sbs_calls_full'] / 184:.1f}"
    kv["ev/scale/sbsshare"] = f"{100 * sc['sbs_share']:.0f}"
    kv["ev/scale/prefix"] = f"{100 * sc['sbs_prefix_share']:.0f}"
    kv["ev/scale/tokenizer"] = sc["tokenizer"].replace("/", "/")
    kv["ev/scale/outtok"] = str(sc["out_tokens_per_call"])
    kv["ev/scale/tokdiff"] = f"{100 * (sc['tok_grid'] / sc['progress_report']['tokens_grid'] - 1):+.1f}"
    for j, c in sc["cost"].items():
        for k, v in c.items():
            kv[f"ev/cost/{j}/{k.replace('_', '')}"] = f"{v:,.2f}"
    kv["ev/cost/total/gridnocache"] = f"{sum(c['grid_nocache'] for c in sc['cost'].values()):,.0f}"
    kv["ev/cost/total/gridcache"] = f"{sum(c['grid_cache'] for c in sc['cost'].values()):,.0f}"
    for row in r["table1"]:
        if row["gt"] == "with_gt":
            kv[f"ev/t1/{row['subset']}/{row['method']}/{row['target']}/ci"] = f"[{row['lo']:.1f}, {row['hi']:.1f}]"
    nd = [d for d in r["table1_diffs"] if d["gt"] == "with_gt"]
    kv["ev/t1/ndiffs"] = str(len(nd))
    kv["ev/t1/ndist"] = str(sum(d["distinguishable"] for d in nd))
    for d in r["table1_diffs"]:
        if d["gt"] == "with_gt":
            k = f"ev/diff/{d['subset']}/{d['a']}/{d['b']}/{d['target']}"
            kv[k] = f"{d['diff']:+.1f}"
            kv[k + "/ci"] = f"[{d['lo']:+.1f}, {d['hi']:+.1f}]"
            kv[k + "/abs"] = f"{abs(d['diff']):.1f}"
    for name in ("instability_sd", "instability_se"):
        L = r[name]
        kv[f"ev/{name}/lam"] = f"{L['lam']:.2f}"
        kv[f"ev/{name}/ci"] = f"[{L['lo']:.2f}, {L['hi']:.2f}]"
        for tgt, v in L["by_target"].items():
            kv[f"ev/{name}/{tgt}"] = f"{v['lam']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]"
    L = r["instability_sd"]
    kv["ev/lam/df"] = str(L["df"])
    kv["ev/lam/k"] = str(L["k"])
    # implied probability that two runs differ in correctness, GPT-4o AAO baseline cells
    base = PUBLISHED["dover_table5"]["rows"]["baseline_gpt4o"]
    for (s, tgt), (m, _) in zip(CELLS, base):
        mu = m / 100
        for nm, lam in (("", L["lam"]), ("lo", L["lo"]), ("hi", min(L["hi"], 1.0))):
            kv[f"ev/cflip/{s}/{tgt}{'/' + nm if nm else ''}"] = f"{100 * 2 * lam * mu * (1 - mu):.1f}"
    for f in r["format_effect"]:
        kv[f"ev/fmt/{f['subset']}/{f['target']}"] = f"{f['diff']:+.1f}"
        kv[f"ev/fmt/{f['subset']}/{f['target']}/ci"] = f"[{f['lo']:+.1f}, {f['hi']:+.1f}]"
    for j in r["judge_bounds"]:
        kv[f"ev/jb/{j['protocol']}/{j['a']}/{j['b']}/{j['target']}"] = f"{j['min_disagreement']:.1f}"
    for s, b in r["binary_search"].items():
        kv[f"ev/bs/{s}/q"] = f"{b['q']:.3f}"
        kv[f"ev/bs/{s}/qci"] = f"[{b['q_lo']:.3f}, {b['q_hi']:.3f}]"
        kv[f"ev/bs/{s}/check"] = f"{b['check_protocol_code']:.1f}"
        kv[f"ev/bs/{s}/rand"] = f"{b['q_random_check']:.1f}"
        kv[f"ev/bs/{s}/pub"] = f"{b['published_step']:.1f}"
    for s, v in r["step_by_step"].items():
        kv[f"ev/sbs/{s}/f"] = f"{v['f']:.3f}"
        kv[f"ev/sbs/{s}/s"] = f"{v['s']:.2f}"
        kv[f"ev/sbs/{s}/fitstep"] = f"{v['fit_step']:.1f}"
        kv[f"ev/sbs/{s}/fitagent"] = f"{v['fit_agent']:.1f}"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("% Generated by `jr evidence`. Do not edit by hand.\n")
        for k in sorted(kv):
            fh.write(f"\\jrset{{{k}}}{{{kv[k]}}}\n")


def figure_table1(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.1), sharey=True)
    methods = ["all_at_once", "binary_search", "step_by_step"]
    labels = {"all_at_once": "all-at-once", "binary_search": "binary search", "step_by_step": "step-by-step"}
    cols = {"agent": "#1f6f8b", "step": "#8a4f9e"}
    for ax, s in zip(axes, ("AG", "HC")):
        for k, tgt in enumerate(("agent", "step")):
            rr = [next(r for r in rows if r["gt"] == "with_gt" and r["subset"] == s and r["method"] == m
                       and r["target"] == tgt) for m in methods]
            y = np.arange(len(methods)) + (0.18 if k == 0 else -0.18)
            x = [r["published"] for r in rr]
            ax.errorbar(x, y, xerr=[[r["published"] - r["lo"] for r in rr], [r["hi"] - r["published"] for r in rr]],
                        fmt="o", ms=3, color=cols[tgt], capsize=2, lw=0.9, label=tgt)
            rnd = next(r for r in rows if r["gt"] == "with_gt" and r["subset"] == s and r["method"] == "random"
                       and r["target"] == tgt)
            ax.axvline(rnd["published"], color=cols[tgt], ls=":", lw=0.8)
        ax.set_yticks(range(len(methods)), [labels[m] for m in methods])
        ax.set_title(f"{'Algorithm-Generated' if s == 'AG' else 'Hand-Crafted'} (n={N[s]})", fontsize=8)
        ax.set_xlabel("published accuracy, % (95% Wilson CI)")
        ax.set_xlim(0, 80)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
