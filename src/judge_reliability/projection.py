"""Calibrated Monte Carlo projection of the unfinished judge experiment.

    jr project --data data/whowhen --evidence results/evidence/evidence.json --out results/projection

THESE ARE PROJECTIONS, NOT MEASUREMENTS. They answer: "if a judge behaves like
GPT-4o did in published re-runs of Who&When, what would our planned
measurements most likely show, and how uncertain is that?"

Generative model, run on the 184 real Who&When tasks (real step counts, real
agent lists, real gold labels):
* task t is answered correctly with probability p_t ~ Beta(mu*phi, (1-mu)*phi),
  phi = lambda / (1 - lambda);
* mu (accuracy) comes from DoVer's three-run GPT-4o reproduction (all-at-once,
  with ground truth), per subset and target, with a Beta posterior for n tasks;
* lambda (run-to-run instability) comes from the pooled DoVer spreads
  (results/evidence), drawn from its chi-square sampling distribution;
* a wrong answer repeats the task's "preferred" wrong label with probability
  omega, else is uniform over the other wrong labels. omega is NOT identified by
  any published number, so it is drawn from Uniform(0.2, 0.9) and reported in
  the sensitivity analysis.
Each replication draws parameters, simulates 20 samples per task, and runs the
SAME estimators used for real data (metrics.py). Intervals are 2.5-97.5%
percentiles across replications (prediction intervals).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist, chi2, norm

from .data import load_whowhen
from .metrics import (factor_disagreement_per_task, majority_vote_gain, runs_for, runs_needed_curve,
                      self_agreement)
from .parse import normalize_agent

# GPT-4o, all-at-once, with ground truth: DoVer Table 5 three-run means (agent %, step %)
MU = {"AG": (55.16, 15.28), "HC": (55.17, 6.04)}
NSUB = {"AG": 126, "HC": 58}
OMEGA_RANGE = (0.2, 0.9)


def _labels(task, target):
    if target == "agent":
        labs = sorted({normalize_agent(a) for a in task.agents})
        return labs, normalize_agent(task.mistake_agent)
    return [str(i) for i in range(task.n_steps)], str(task.mistake_step)


def draw_params(rng, ev, lam=None, omega=None, mu_shift=None):
    L = ev["instability_sd"]
    if lam is None:
        lam = min(0.99, L["lam"] * L["df"] / chi2.rvs(L["df"], random_state=rng))
    if omega is None:
        omega = rng.uniform(*OMEGA_RANGE)
    mus = {}
    for s, (a, st) in MU.items():
        n = NSUB[s]
        if mu_shift is None:
            mus[s] = tuple(rng.beta(n * m / 100 + 0.5, n * (1 - m / 100) + 0.5) for m in (a, st))
        else:
            mus[s] = tuple(min(0.99, max(0.01, m / 100 + mu_shift * np.sqrt((m / 100) * (1 - m / 100) / n)))
                           for m in (a, st))
    return dict(lam=float(lam), omega=float(omega), mu=mus)


def simulate(tasks, params, rng, K=20, latent=None, mu_override=None):
    """Return a verdict DataFrame (task, sample, agent_v, step_v, agent_ok, step_ok)."""
    lam, omega = params["lam"], params["omega"]
    phi = lam / (1 - lam)
    rows = []
    for i, t in enumerate(tasks):
        code = "AG" if t.subset == "Algorithm-Generated" else "HC"
        rec = {}
        for k, target in enumerate(("agent", "step")):
            mu = (mu_override or params["mu"])[code][k]
            labs, gold = _labels(t, target)
            u = norm.cdf(latent[i, k]) if latent is not None else rng.random()
            p = float(beta_dist.ppf(u, mu * phi, (1 - mu) * phi))
            wrong = [x for x in labs if x != gold] or ["<none>"]
            pref = wrong[int(rng.integers(len(wrong)))]
            draws = []
            for _ in range(K):
                if rng.random() < p:
                    draws.append(gold)
                elif rng.random() < omega:
                    draws.append(pref)
                else:
                    draws.append(wrong[int(rng.integers(len(wrong)))])
            rec[target] = (draws, gold)
        for s in range(K):
            rows.append(dict(task_id=t.task_id, subset=t.subset, judge="proj", protocol="all_at_once", fmt="raw",
                             sample=s, agent_v=rec["agent"][0][s], step_v=rec["step"][0][s],
                             gold_agent=rec["agent"][1], gold_step=int(rec["step"][1]),
                             agent_ok=float(rec["agent"][0][s] == rec["agent"][1]),
                             step_ok=float(rec["step"][0][s] == rec["step"][1])))
    return pd.DataFrame(rows)


def metrics_for(df, K_main=5, curve=True):
    d5 = df[df["sample"] < K_main]
    out = {}
    for tgt in ("agent", "step"):
        D = factor_disagreement_per_task(d5, "sample", tgt)["D"].mean()
        sa = self_agreement(d5, tgt, B=1)
        mv = majority_vote_gain(d5, tgt, K_main, B=1)
        acc = d5.groupby("task_id")[f"{tgt}_ok"].mean()
        out[tgt] = dict(D=float(D), self_agree=float(sa["mean"].iloc[0]), acc=float(acc.mean()),
                        maj_gain=float(mv["gain"]["mean"]), single=float(mv["single"]["mean"]),
                        majority=float(mv["majority"]["mean"]))
        if curve:
            c = runs_needed_curve(df, tgt, n_perm=20, seed=0)
            out[tgt].update(k1=float(c["settled"].iloc[0]), k90=runs_for(c, 0.90), k95=runs_for(c, 0.95),
                            curve=c["settled"].tolist())
    return out


def cross_factor(tasks, ev, mu_a, mu_b, rho, rng, lam, omega, K=5, subset="AG"):
    """Disagreement between two cells (e.g. two protocols or two judges) whose task difficulties
    are linked by a Gaussian copula with correlation rho. Agent target, one subset."""
    S = [t for t in tasks if t.subset == ("Algorithm-Generated" if subset == "AG" else "Hand-Crafted")]
    z = rng.standard_normal((len(S), 2))
    za = z[:, 0]
    zb = rho * z[:, 0] + np.sqrt(max(0.0, 1 - rho * rho)) * z[:, 1]
    phi = lam / (1 - lam)
    rows = []
    for i, t in enumerate(S):
        labs, gold = _labels(t, "agent")
        wrong = [x for x in labs if x != gold] or ["<none>"]
        pref = wrong[int(rng.integers(len(wrong)))]
        for cell, mu, zz in (("A", mu_a, za[i]), ("B", mu_b, zb[i])):
            p = float(beta_dist.ppf(norm.cdf(zz), mu * phi, (1 - mu) * phi))
            for s in range(K):
                if rng.random() < p:
                    v = gold
                elif rng.random() < omega:
                    v = pref
                else:
                    v = wrong[int(rng.integers(len(wrong)))]
                rows.append(dict(task_id=t.task_id, judge="j", protocol=cell, fmt="raw", sample=s, agent_v=v))
    df = pd.DataFrame(rows)
    r = factor_disagreement_per_task(df, "protocol", "agent")
    return float(r["D"].mean()), float(r["excess"].mean())


def power_noise_vs_ambiguity(tasks, ev, rng, effects=(0.0, 0.25, 0.5, 0.75, 1.0), reps=200, n_perm=999):
    """Power of the 40-unanimous vs 80-disputed comparison. Effect e scales instability up on disputed
    logs and down on unanimous ones (lambda * (1 +- e/2), capped); the realised flip-rate difference
    is recorded with the detection rate of a two-sided permutation test (alpha = 0.05)."""
    AG = [t for t in tasks if t.subset == "Algorithm-Generated"][:120]
    L = ev["instability_sd"]["lam"]
    res = []
    for e in effects:
        diffs, hits = [], 0
        for _ in range(reps):
            idx = rng.permutation(len(AG))
            unan = set(idx[:40])
            omega = rng.uniform(*OMEGA_RANGE)
            flips = np.zeros(len(AG))
            for i, t in enumerate(AG):
                lam = min(0.99, L * (1 - e / 2)) if i in unan else min(0.99, L * (1 + e / 2))
                phi = lam / (1 - lam)
                labs, gold = _labels(t, "agent")
                wrong = [x for x in labs if x != gold] or ["<none>"]
                pref = wrong[int(rng.integers(len(wrong)))]
                p = rng.beta(MU["AG"][0] / 100 * phi, (1 - MU["AG"][0] / 100) * phi)
                v = []
                for _ in range(5):
                    if rng.random() < p:
                        v.append(gold)
                    elif rng.random() < omega:
                        v.append(pref)
                    else:
                        v.append(wrong[int(rng.integers(len(wrong)))])
                c = pd.Series(v).value_counts().values
                flips[i] = 1 - (c * (c - 1)).sum() / 20
            m = np.array([i in unan for i in range(len(AG))])
            d = flips[~m].mean() - flips[m].mean()
            perm = np.array([(lambda q: q[40:].mean() - q[:40].mean())(rng.permutation(flips)) for _ in range(n_perm)])
            p_val = (np.sum(np.abs(perm) >= abs(d)) + 1) / (n_perm + 1)
            diffs.append(d)
            hits += p_val < 0.05
        res.append(dict(effect=e, mean_diff=float(np.mean(diffs)), power=hits / reps))
    return res


def summarize(vals):
    v = np.array([x for x in vals if x is not None and not np.isnan(x)], dtype=float)
    return dict(median=float(np.median(v)), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)),
                n=int(len(v)))


def run_projection(data_dir, evidence_json, out_dir, reps=200, seed=2026) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks = load_whowhen(data_dir)
    ev = json.load(open(evidence_json))
    rng = np.random.default_rng(seed)

    # 1) main projection with full parameter uncertainty
    reps_out, curves = [], {"agent": [], "step": []}
    for r in range(reps):
        prm = draw_params(rng, ev)
        m = metrics_for(simulate(tasks, prm, rng))
        reps_out.append(dict(params=prm, metrics={t: {k: v for k, v in m[t].items() if k != "curve"} for t in m}))
        for t in curves:
            curves[t].append(m[t]["curve"])
    main = {}
    for tgt in ("agent", "step"):
        main[tgt] = {k: summarize([r["metrics"][tgt][k] for r in reps_out])
                     for k in ("D", "self_agree", "acc", "maj_gain", "single", "majority", "k1", "k90", "k95")}
        arr = np.array(curves[tgt])
        main[tgt]["curve_median"] = np.median(arr, axis=0).tolist()
        main[tgt]["curve_lo"] = np.percentile(arr, 2.5, axis=0).tolist()
        main[tgt]["curve_hi"] = np.percentile(arr, 97.5, axis=0).tolist()

    # 2) one-at-a-time sensitivity (expected values over 30 replications each)
    L = ev["instability_sd"]
    settings = {"central": {}, "lambda_low": {"lam": L["lo"]}, "lambda_high": {"lam": min(0.99, L["hi"])},
                "omega_low": {"omega": 0.2}, "omega_high": {"omega": 0.9},
                "mu_low": {"mu_shift": -1.96}, "mu_high": {"mu_shift": 1.96}}
    sens = {}
    for name, kw in settings.items():
        r2 = np.random.default_rng(seed + 1)
        vals = []
        for _ in range(30):
            kw2 = dict(lam=kw.get("lam", L["lam"]), omega=kw.get("omega", 0.55), mu_shift=kw.get("mu_shift", 0.0))
            prm = draw_params(r2, ev, **kw2)
            vals.append(metrics_for(simulate(tasks, prm, r2, K=20), curve=True))
        sens[name] = {tgt: {k: float(np.mean([v[tgt][k] for v in vals if v[tgt][k] is not None]))
                            for k in ("D", "self_agree", "maj_gain", "k90")} for tgt in ("agent", "step")}

    # 3) cross-factor disagreement vs dependence rho (published accuracy pairs)
    pairs = {"protocol_AG": ("AG", 0.5433, 0.3520), "judge_HC": ("HC", 0.5431, 0.4138)}
    rhos = [0.0, 0.25, 0.5, 0.75, 0.95]
    cross = {}
    for name, (sub, a, b) in pairs.items():
        cross[name] = dict(lower_bound=abs(a - b), points=[])
        for rho in rhos:
            r3 = np.random.default_rng(seed + 7)
            Ds, Es = [], []
            for _ in range(40):
                lam = min(0.99, L["lam"] * L["df"] / chi2.rvs(L["df"], random_state=r3))
                D, E = cross_factor(tasks, ev, a, b, rho, r3, lam, r3.uniform(*OMEGA_RANGE), subset=sub)
                Ds.append(D)
                Es.append(E)
            cross[name]["points"].append(dict(rho=rho, D=summarize(Ds), excess=summarize(Es)))

    # 4) power of the noise-vs-ambiguity test
    power = power_noise_vs_ambiguity(tasks, ev, np.random.default_rng(seed + 11))

    res = dict(note="PROJECTIONS from a calibrated model; not measurements of any judge.",
               reps=reps, seed=seed, main=main, sensitivity=sens, cross=cross, power=power,
               mu=MU, omega_range=OMEGA_RANGE, instability=dict(lam=L["lam"], lo=L["lo"], hi=L["hi"]))
    json.dump(res, open(out / "projection.json", "w"), indent=2, default=float)
    write_numbers(res, out / "numbers_projection.tex")
    figure(res, out / "fig_projection.pdf")
    return res


def write_numbers(r, path):
    kv = {"pj/reps": str(r["reps"])}
    pct = lambda x: f"{100 * x:.1f}"
    for tgt, m in r["main"].items():
        for k in ("D", "self_agree", "acc", "maj_gain", "single", "majority", "k1"):
            s = m[k]
            kv[f"pj/{tgt}/{k}"] = f"{pct(s['median'])} [{pct(s['lo'])}, {pct(s['hi'])}]"
            kv[f"pj/{tgt}/{k}/m"] = pct(s["median"])
        for k in ("k90", "k95"):
            s = m[k]
            kv[f"pj/{tgt}/{k}"] = f"{s['median']:.0f} [{s['lo']:.0f}, {s['hi']:.0f}]"
            kv[f"pj/{tgt}/{k}/m"] = f"{s['median']:.0f}"
    for name, s in r["sensitivity"].items():
        for tgt, m in s.items():
            for k, v in m.items():
                kv[f"pj/sens/{name}/{tgt}/{k}"] = f"{v:.1f}" if k == "k90" else pct(v)
    dv = [m["agent"]["D"] for m in r["sensitivity"].values()]
    kv["pj/sens/agentDmin"], kv["pj/sens/agentDmax"] = pct(min(dv)), pct(max(dv))
    for name, c in r["cross"].items():
        kv[f"pj/cross/{name}/lb"] = pct(c["lower_bound"])
        for p in c["points"]:
            tag = str(p["rho"]).replace(".", "")
            kv[f"pj/cross/{name}/{tag}"] = f"{pct(p['D']['median'])} [{pct(p['D']['lo'])}, {pct(p['D']['hi'])}]"
            kv[f"pj/cross/{name}/{tag}/ex"] = pct(p["excess"]["median"])
    pw = sorted(r["power"], key=lambda q: q["mean_diff"])
    xs, ys = [100 * q["mean_diff"] for q in pw], [q["power"] for q in pw]
    mde = next((xs[i - 1] + (0.8 - ys[i - 1]) * (xs[i] - xs[i - 1]) / (ys[i] - ys[i - 1])
                for i in range(1, len(xs)) if ys[i - 1] < 0.8 <= ys[i]), None)
    kv["pj/pow/mde80"] = f"{mde:.0f}" if mde is not None else (f"$>${xs[-1]:.0f}" if ys[-1] < 0.8 else f"$<${xs[0]:.0f}")
    for p in r["power"]:
        tag = str(int(round(100 * p["effect"])))
        kv[f"pj/pow/{tag}/diff"] = pct(p["mean_diff"])
        kv[f"pj/pow/{tag}/power"] = f"{100 * p['power']:.0f}"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("% Generated by `jr project`. PROJECTIONS, not measurements. Do not edit by hand.\n")
        for k in sorted(kv):
            fh.write(f"\\jrset{{{k}}}{{{kv[k]}}}\n")


def figure(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "font.family": "serif"})
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 1.95))
    cols = {"agent": "#1f6f8b", "step": "#8a4f9e"}
    for tgt in ("agent", "step"):
        m = r["main"][tgt]
        k = np.arange(1, len(m["curve_median"]) + 1)
        ax[0].plot(k, 100 * np.array(m["curve_median"]), color=cols[tgt], lw=1.2, label=tgt)
        ax[0].fill_between(k, 100 * np.array(m["curve_lo"]), 100 * np.array(m["curve_hi"]), color=cols[tgt], alpha=0.2)
    for lvl in (90, 95):
        ax[0].axhline(lvl, color="grey", lw=0.5, ls=":")
    ax[0].set_xlabel("samples k")
    ax[0].set_ylabel("majority settled (%)")
    ax[0].set_title("(a) runs needed", fontsize=7.5)
    ax[0].legend(frameon=False, loc="lower right")
    names = {"protocol_AG": "protocol (AAO vs SBS, AG)", "judge_HC": "judge (GPT-4o vs o1, HC)"}
    for (name, c), col in zip(r["cross"].items(), ("#c0392b", "#2c7a3f")):
        x = [p["rho"] for p in c["points"]]
        y = [100 * p["D"]["median"] for p in c["points"]]
        lo = [100 * p["D"]["lo"] for p in c["points"]]
        hi = [100 * p["D"]["hi"] for p in c["points"]]
        ax[1].plot(x, y, marker="o", ms=2.5, color=col, lw=1, label=names[name])
        ax[1].fill_between(x, lo, hi, color=col, alpha=0.15)
        ax[1].axhline(100 * c["lower_bound"], color=col, lw=0.8, ls="--")
    ax[1].set_xlabel(r"task-difficulty correlation $\rho$")
    ax[1].set_ylabel("agent disagreement D (%)")
    ax[1].set_title("(b) cross-cell disagreement", fontsize=7.5)
    ax[1].legend(frameon=False, fontsize=6, loc="upper right")
    ax[1].set_ylim(0, 100)
    pw = r["power"]
    ax[2].plot([100 * p["mean_diff"] for p in pw], [100 * p["power"] for p in pw], marker="o", ms=2.5, color="k", lw=1)
    ax[2].axhline(80, color="grey", lw=0.5, ls=":")
    ax[2].set_xlabel("true flip-rate gap (points)")
    ax[2].set_ylabel("power (%)")
    ax[2].set_title("(c) power, 40 vs 80 logs", fontsize=7.5)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(path)
    plt.close(fig)
