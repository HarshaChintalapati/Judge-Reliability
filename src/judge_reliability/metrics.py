"""Reliability statistics. All confidence intervals resample *tasks*.

Notation: a verdict v(t, j, p, f, s) is the label (agent or step) that judge j
returns for task t under protocol p, log format f and sample s.

* Factor disagreement D_X: probability that two verdicts for the same task that
  differ in factor X (and agree on every other design factor) are different.
  For X = sample, the pairs are two different samples of the same cell. For
  X in {judge, protocol, fmt}, the pairs come from different levels of X with any
  samples, so D_X contains sampling noise; the excess
  Delta_X = D_X - (within-level disagreement over the same groups) is the part
  caused by changing X itself.
* Self-agreement: share of tasks on which all samples of one cell agree.
* Fleiss' kappa across judges on each judge's majority verdict.
* Runs-needed curve: probability that the majority of the first k samples is a
  mode of all K samples (averaged over random sample orders).
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from .parse import NONE

DESIGN = ("judge", "protocol", "fmt")
TARGETS = ("agent", "step")


# --------------------------------------------------------------------------- frames
def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["agent_v"] = df["pred_agent"].fillna(NONE).replace("", NONE).astype(str)
    step = pd.to_numeric(df["pred_step"], errors="coerce")
    df["step_v"] = step.map(lambda x: NONE if pd.isna(x) else str(int(x)))
    gold_step = pd.to_numeric(df["gold_step"], errors="coerce")
    df["agent_ok"] = (df["agent_v"] == df["gold_agent"].astype(str)).astype(float)
    df["step_ok"] = np.where(gold_step.isna(), np.nan, (step == gold_step).astype(float))
    return df


# ---------------------------------------------------------------------- bootstrap
def bootstrap_mean(values, B: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Mean of per-task values with a percentile bootstrap CI over tasks."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, n=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    boots = v[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return dict(mean=float(v.mean()), lo=float(lo), hi=float(hi), n=int(len(v)))


def bootstrap_stat(rows: list, stat, B: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Any statistic of a list of per-task items, CI by resampling the items."""
    n = len(rows)
    if n == 0:
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, n=0)
    est = stat(rows)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        val = stat([rows[i] for i in idx])
        if not np.isnan(val):
            boots.append(val)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2]) if boots else (np.nan, np.nan)
    return dict(mean=float(est), lo=float(lo), hi=float(hi), n=n)


# --------------------------------------------------------------------- accuracy
def per_task_accuracy(df: pd.DataFrame, target: str) -> pd.Series:
    """Accuracy of one cell (or several), averaged over samples within each task."""
    return df.groupby("task_id")[f"{target}_ok"].mean()


def accuracy_table(df: pd.DataFrame, B=2000, seed=0) -> pd.DataFrame:
    out = []
    for keys, g in df.groupby(list(DESIGN) + ["subset_group"]):
        for tgt in TARGETS:
            r = bootstrap_mean(per_task_accuracy(g, tgt).values, B, seed)
            out.append(dict(zip(list(DESIGN) + ["subset_group"], keys), target=tgt,
                            samples=g["sample"].nunique(), **r))
    return pd.DataFrame(out)


def majority(labels: list[str]) -> str:
    """Most common label; ties go to the label that appeared first."""
    c = Counter(labels)
    top = max(c.values())
    for x in labels:
        if c[x] == top:
            return x
    raise ValueError("empty")


def majority_vote_gain(df: pd.DataFrame, target: str, k: int, B=2000, seed=0) -> dict:
    """Accuracy of the majority of the first k samples vs. the mean single-sample accuracy."""
    rows = []
    for _, g in df.sort_values("sample").groupby("task_id"):
        if g["sample"].nunique() < k:
            continue
        g = g.drop_duplicates("sample").head(k)
        gold = g["gold_agent"].iloc[0] if target == "agent" else g["gold_step"].iloc[0]
        if target == "step" and pd.isna(gold):
            continue
        gold = str(gold) if target == "agent" else str(int(gold))
        maj = float(majority(list(g[f"{target}_v"])) == gold)
        rows.append((g[f"{target}_ok"].mean(), maj))
    if not rows:
        return {}
    single = np.array([r[0] for r in rows])
    maj = np.array([r[1] for r in rows])
    return dict(k=k, n=len(rows), single=bootstrap_mean(single, B, seed),
                majority=bootstrap_mean(maj, B, seed), gain=bootstrap_mean(maj - single, B, seed))


# ------------------------------------------------------------ factor disagreement
def _pair_counts(labels_by_level: dict) -> tuple[float, float, float, float]:
    """Return (cross_disagree, cross_pairs, within_disagree, within_pairs)."""
    cross_pairs = cross_agree = 0.0
    for a, b in combinations(list(labels_by_level), 2):
        ca, cb = Counter(labels_by_level[a]), Counter(labels_by_level[b])
        cross_pairs += len(labels_by_level[a]) * len(labels_by_level[b])
        cross_agree += sum(ca[x] * cb[x] for x in ca)
    within_pairs = within_agree = 0.0
    for labs in labels_by_level.values():
        c = Counter(labs)
        n = len(labs)
        within_pairs += n * (n - 1) / 2
        within_agree += sum(m * (m - 1) / 2 for m in c.values())
    return cross_pairs - cross_agree, cross_pairs, within_pairs - within_agree, within_pairs


def factor_disagreement_per_task(df: pd.DataFrame, factor: str, target: str) -> pd.DataFrame:
    """Per-task D_X and within-level disagreement over the same groups."""
    col = f"{target}_v"
    if factor == "sample":
        others = list(DESIGN)
    else:
        others = [d for d in DESIGN if d != factor]
    rows = []
    for tid, gt in df.groupby("task_id"):
        cd = cp = wd = wp = 0.0
        for _, g in gt.groupby(others):
            if factor == "sample":
                labs = {0: list(g[col])}
                _, _, d, p = _pair_counts(labs)
                wd += d
                wp += p
                cd += d
                cp += p
            else:
                labs = {lvl: list(gg[col]) for lvl, gg in g.groupby(factor)}
                if len(labs) < 2:
                    continue
                a, b, c, d = _pair_counts(labs)
                cd, cp, wd, wp = cd + a, cp + b, wd + c, wp + d
        if cp > 0:
            rows.append(dict(task_id=tid, D=cd / cp, within=(wd / wp) if wp > 0 else np.nan))
    out = pd.DataFrame(rows, columns=["task_id", "D", "within"])
    out["excess"] = out["D"] - out["within"]
    return out


def factor_table(df: pd.DataFrame, factors=("sample", "fmt", "protocol", "judge"), B=2000, seed=0):
    out = []
    for f in factors:
        for tgt in TARGETS:
            pt = factor_disagreement_per_task(df, f, tgt)
            if pt.empty:
                continue
            d = bootstrap_mean(pt["D"].values, B, seed)
            e = bootstrap_mean(pt["excess"].values, B, seed)
            out.append(dict(factor=f, target=tgt, n_tasks=d["n"], D=d["mean"], D_lo=d["lo"], D_hi=d["hi"],
                            excess=e["mean"], excess_lo=e["lo"], excess_hi=e["hi"]))
    return pd.DataFrame(out)


# ------------------------------------------------------------- self-agreement
def self_agreement(df: pd.DataFrame, target: str, B=2000, seed=0) -> pd.DataFrame:
    out = []
    for keys, g in df.groupby(list(DESIGN)):
        if g["sample"].nunique() < 2:
            continue
        per = g.groupby("task_id")[f"{target}_v"].agg(lambda s: float(s.nunique() == 1))
        r = bootstrap_mean(per.values, B, seed)
        out.append(dict(zip(DESIGN, keys), target=target, samples=g["sample"].nunique(), **r))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ Fleiss' kappa
def fleiss_kappa(counts: np.ndarray) -> float:
    """counts: subjects x categories, every row summing to the same number of raters."""
    counts = np.asarray(counts, dtype=float)
    N, _ = counts.shape
    n = counts.sum(axis=1)
    if N == 0 or not np.allclose(n, n[0]) or n[0] < 2:
        return np.nan
    n = n[0]
    p_j = counts.sum(axis=0) / (N * n)
    P_i = ((counts ** 2).sum(axis=1) - n) / (n * (n - 1))
    Pbar, Pe = P_i.mean(), (p_j ** 2).sum()
    return float((Pbar - Pe) / (1 - Pe)) if Pe < 1 else np.nan


def _kappa_from_rows(rows: list[list[str]]) -> float:
    cats = sorted({x for r in rows for x in r})
    ix = {c: i for i, c in enumerate(cats)}
    m = np.zeros((len(rows), len(cats)))
    for i, r in enumerate(rows):
        for x in r:
            m[i, ix[x]] += 1
    return fleiss_kappa(m)


def judge_kappa(df: pd.DataFrame, target: str, B=2000, seed=0) -> pd.DataFrame:
    out = []
    for (p, f), g in df.groupby(["protocol", "fmt"]):
        judges = sorted(g["judge"].unique())
        if len(judges) < 2:
            continue
        rows = []
        for _, gt in g.sort_values("sample").groupby("task_id"):
            maj = [majority(list(gt[gt["judge"] == j][f"{target}_v"])) for j in judges
                   if (gt["judge"] == j).any()]
            if len(maj) == len(judges):
                rows.append(maj)
        r = bootstrap_stat(rows, _kappa_from_rows, B, seed)
        out.append(dict(protocol=p, fmt=f, target=target, judges=",".join(judges), **r))
    return pd.DataFrame(out)


# ------------------------------------------------------------- runs-needed curve
def runs_needed_curve(df: pd.DataFrame, target: str, n_perm: int = 200, seed: int = 0) -> pd.DataFrame:
    """P(majority of first k samples is a mode of all K samples), k = 1..K."""
    rng = np.random.default_rng(seed)
    seqs = []
    for _, g in df.sort_values("sample").groupby("task_id"):
        seqs.append(list(g[f"{target}_v"]))
    if not seqs:
        return pd.DataFrame(columns=["k", "settled"])
    K = min(len(s) for s in seqs)
    hits = np.zeros(K)
    for s in seqs:
        s = s[:K]
        c = Counter(s)
        modes = {x for x, m in c.items() if m == max(c.values())}
        for _ in range(n_perm):
            perm = [s[i] for i in rng.permutation(K)]
            for k in range(1, K + 1):
                hits[k - 1] += majority(perm[:k]) in modes
    curve = hits / (len(seqs) * n_perm)
    return pd.DataFrame({"k": np.arange(1, K + 1), "settled": curve, "K": K, "n_tasks": len(seqs)})


def runs_for(curve: pd.DataFrame, level: float):
    hit = curve[curve["settled"] >= level]
    return int(hit["k"].iloc[0]) if len(hit) else None


# ----------------------------------------------------------- noise vs ambiguity
def per_task_seed_flip(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Mean within-cell disagreement between samples, and whether any cell flips."""
    rows = []
    col = f"{target}_v"
    for tid, gt in df.groupby("task_id"):
        ds, any_flip = [], 0.0
        for _, g in gt.groupby(list(DESIGN)):
            labs = list(g[col])
            if len(labs) < 2:
                continue
            _, _, d, p = _pair_counts({0: labs})
            ds.append(d / p)
            any_flip = max(any_flip, float(len(set(labs)) > 1))
        if ds:
            rows.append(dict(task_id=tid, flip=float(np.mean(ds)), any_flip=any_flip))
    return pd.DataFrame(rows, columns=["task_id", "flip", "any_flip"])


def noise_vs_ambiguity(df: pd.DataFrame, overlap: pd.DataFrame, target: str,
                       B=2000, seed=0, n_perm=10000) -> dict:
    from scipy.stats import spearmanr
    ft = per_task_seed_flip(df, target).merge(overlap, on="task_id", how="inner")
    if ft.empty:
        return {}
    ua, di = ft[ft["unanimous"]], ft[~ft["unanimous"]]
    rng = np.random.default_rng(seed)
    diff = di["flip"].mean() - ua["flip"].mean()
    boots = []
    for _ in range(B):
        a = ua["flip"].values[rng.integers(0, len(ua), len(ua))] if len(ua) else np.array([np.nan])
        b = di["flip"].values[rng.integers(0, len(di), len(di))] if len(di) else np.array([np.nan])
        boots.append(b.mean() - a.mean())
    pooled = ft["flip"].values
    nu = len(ua)
    perm = np.array([(lambda p: p[nu:].mean() - p[:nu].mean())(rng.permutation(pooled))
                     for _ in range(n_perm)])
    p_val = float((np.abs(perm) >= abs(diff) - 1e-12).mean())
    flips_total = ft["any_flip"].sum()
    res = dict(n_unanimous=int(len(ua)), n_disputed=int(len(di)),
               flip_unanimous=bootstrap_mean(ua["flip"].values, B, seed),
               flip_disputed=bootstrap_mean(di["flip"].values, B, seed),
               diff=float(diff), diff_lo=float(np.nanquantile(boots, 0.025)),
               diff_hi=float(np.nanquantile(boots, 0.975)), p_perm=p_val,
               ratio=float(di["flip"].mean() / ua["flip"].mean()) if ua["flip"].mean() > 0 else np.nan,
               anyflip_unanimous=float(ua["any_flip"].mean()) if len(ua) else np.nan,
               anyflip_disputed=float(di["any_flip"].mean()) if len(di) else np.nan,
               share_flips_on_unanimous=float(ua["any_flip"].sum() / flips_total) if flips_total else np.nan)
    if "graded_agreement" in ft and ft["graded_agreement"].notna().sum() > 3:
        rho, p = spearmanr(ft["graded_agreement"], ft["flip"], nan_policy="omit")
        res.update(spearman_rho=float(rho), spearman_p=float(p))
    return res
