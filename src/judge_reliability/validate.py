"""Validate the statistics on synthetic data where the true values are known.

    jr validate --out results/validation --reps 300

This is a check of our analysis code, not a result about real judges. It
generates verdicts from a known process (184 tasks, 5 samples per cell, each
task with its own label distribution), runs the exact estimators used on real
data, and reports bias and 95%-CI coverage against the true superpopulation
values. It also checks Fleiss' kappa against a published worked example and
against statsmodels, and computes the precision limits that the task counts
impose (CI half-widths and minimum detectable differences).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from .metrics import bootstrap_mean, factor_disagreement_per_task, fleiss_kappa

# Fleiss' kappa worked example (Wikipedia, "Fleiss' kappa"; 10 subjects, 14 raters, 5 categories).
FLEISS_EXAMPLE = np.array([[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0],
                           [2, 2, 8, 1, 1], [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2],
                           [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]])
FLEISS_EXAMPLE_KAPPA = 0.210


def _task_dist(rng, n_agents):
    """A task's label distribution: modal label w.p. q ~ Beta(4, 1.6), rest uniform."""
    q = rng.beta(4.0, 1.6)
    modal = 0 if rng.random() < 0.55 else int(rng.integers(1, n_agents))  # label 0 = gold
    p = np.full(n_agents, (1 - q) / (n_agents - 1))
    p[modal] = q
    return p


def _shifted(rng, p, shift):
    """Under the alternative, a second factor level moves the mode on a share of tasks."""
    if rng.random() >= shift:
        return p
    return np.roll(p, int(rng.integers(1, len(p))))


def _truth(n=200_000, shift=0.0, seed=99):
    rng = np.random.default_rng(seed)
    d = acc = ex = 0.0
    for _ in range(n):
        k = int(rng.integers(2, 6))
        p = _task_dist(rng, k)
        q = _shifted(rng, p, shift)
        d += 1 - (p ** 2).sum()
        acc += p[0]
        ex += 0.5 * ((p - q) ** 2).sum()
    return d / n, acc / n, ex / n


def _sample_df(rng, n_tasks, K, shift):
    rows = []
    for t in range(n_tasks):
        k = int(rng.integers(2, 6))
        p = _task_dist(rng, k)
        q = _shifted(rng, p, shift)
        for fmt, dist in (("raw", p), ("numbered", q)):
            labs = rng.choice(k, size=K, p=dist)
            for s, lab in enumerate(labs):
                rows.append(dict(task_id=t, judge="j", protocol="p", fmt=fmt, sample=s,
                                 agent_v=str(lab), agent_ok=float(lab == 0)))
    return pd.DataFrame(rows)


def coverage_study(reps=300, n_tasks=184, K=5, B=1000, seed=0, shift=0.0):
    true_d, true_acc, true_ex = _truth(shift=shift)
    rng = np.random.default_rng(seed)
    est = {"D_sample": [], "accuracy": [], "excess_fmt": []}
    cover = {k: 0 for k in est}
    widths = {k: [] for k in est}
    reject0 = 0
    for r in range(reps):
        df = _sample_df(rng, n_tasks, K, shift)
        raw = df[df["fmt"] == "raw"]
        d = factor_disagreement_per_task(raw, "sample", "agent")
        rd = bootstrap_mean(d["D"].values, B, seed + r)
        ra = bootstrap_mean(raw.groupby("task_id")["agent_ok"].mean().values, B, seed + r)
        e = factor_disagreement_per_task(df, "fmt", "agent")
        re_ = bootstrap_mean(e["excess"].values, B, seed + r)
        for key, res, truth in (("D_sample", rd, true_d), ("accuracy", ra, true_acc), ("excess_fmt", re_, true_ex)):
            est[key].append(res["mean"])
            cover[key] += res["lo"] <= truth <= res["hi"]
            widths[key].append(res["hi"] - res["lo"])
        reject0 += not (re_["lo"] <= 0 <= re_["hi"])
    out = {}
    for key, truth in (("D_sample", true_d), ("accuracy", true_acc), ("excess_fmt", true_ex)):
        v = np.array(est[key])
        out[key] = dict(truth=truth, mean_estimate=float(v.mean()), bias=float(v.mean() - truth),
                        coverage=cover[key] / reps, mean_ci_width=float(np.mean(widths[key])))
    out["excess_ci_excludes_zero_rate"] = reject0 / reps
    return out


def kappa_checks(n_random=200, seed=0):
    from statsmodels.stats.inter_rater import fleiss_kappa as sm_fleiss
    ours = fleiss_kappa(FLEISS_EXAMPLE)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_random):
        n_sub, n_cat, n_rat = int(rng.integers(5, 200)), int(rng.integers(2, 8)), int(rng.integers(2, 6))
        m = np.zeros((n_sub, n_cat))
        for i in range(n_sub):
            m[i] = np.bincount(rng.integers(0, n_cat, n_rat), minlength=n_cat)
        a, b = fleiss_kappa(m), sm_fleiss(m, method="fleiss")
        if np.isfinite(a) and np.isfinite(b):
            diffs.append(abs(a - b))
    return dict(example_ours=ours, example_published=FLEISS_EXAMPLE_KAPPA,
                random_tables=len(diffs), max_abs_diff_vs_statsmodels=float(max(diffs)))


def precision_limits():
    z = norm.ppf(0.975)
    hw = {n: z * np.sqrt(0.25 / n) for n in (184, 126, 58, 120, 80, 40)}
    zb = norm.ppf(0.8)
    mde = {}
    for p in (0.2, 0.5):
        mde[p] = (z + zb) * np.sqrt(p * (1 - p) * (1 / 40 + 1 / 80))
    return dict(ci_halfwidth_p50={str(k): v for k, v in hw.items()},
                mde_40_vs_80={str(k): v for k, v in mde.items()})


def run_validation(out_dir, reps=300, B=1000, seed=0) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(settings=dict(reps=reps, n_tasks=184, samples=5, bootstrap_B=B, seed=seed),
               null=coverage_study(reps, B=B, seed=seed, shift=0.0),
               alternative=coverage_study(reps, B=B, seed=seed + 1, shift=0.3),
               kappa=kappa_checks(seed=seed), precision=precision_limits())
    json.dump(res, open(out / "validation.json", "w"), indent=2, default=float)
    write_validation_numbers(res, out)
    return res


def write_validation_numbers(res: dict, out: Path):
    """Write the report macros from a validation result (also usable on a saved validation.json)."""
    kv = {}
    for scen in ("null", "alternative"):
        for key in ("D_sample", "accuracy", "excess_fmt"):
            r = res[scen][key]
            kv[f"val/{scen}/{key}/truth"] = f"{100 * r['truth']:.1f}"
            kv[f"val/{scen}/{key}/bias"] = f"{100 * r['bias']:+.2f}"
            kv[f"val/{scen}/{key}/cov"] = f"{100 * r['coverage']:.1f}"
            kv[f"val/{scen}/{key}/width"] = f"{100 * r['mean_ci_width']:.1f}"
        kv[f"val/{scen}/reject"] = f"{100 * res[scen]['excess_ci_excludes_zero_rate']:.1f}"
    kv["val/reps"] = str(res["settings"]["reps"])
    kv["val/kappa/ours"] = f"{res['kappa']['example_ours']:.3f}"
    md = res["kappa"]["max_abs_diff_vs_statsmodels"]
    kv["val/kappa/maxdiff"] = "$<10^{-12}$" if md < 1e-12 else f"{md:.1e}"
    kv["val/kappa/ntables"] = str(res["kappa"]["random_tables"])
    p = res["precision"]
    for n, v in p["ci_halfwidth_p50"].items():
        kv[f"val/hw/{n}"] = f"{100 * v:.1f}"
    for q, v in p["mde_40_vs_80"].items():
        kv[f"val/mde/{int(float(q) * 100)}"] = f"{100 * v:.1f}"
    with open(out / "numbers_validation.tex", "w", encoding="utf-8") as f:
        f.write("% Generated by `jr validate`. Do not edit by hand.\n")
        for k in sorted(kv):
            f.write(f"\\jrset{{{k}}}{{{kv[k]}}}\n")
