"""Tests for the published-evidence reanalysis and the projection model."""

import numpy as np
import pytest

from judge_reliability.data import load_whowhen
from judge_reliability.evidence import (bs_check_with_protocol_code, bs_depth_to_gold, bs_implied_q,
                                        instability_from_dover, newcombe_diff, sbs_probs, wilson)
from judge_reliability.projection import draw_params, metrics_for, simulate

from test_units import FIX


def test_wilson_and_newcombe_reference_values():
    lo, hi = wilson(0.5, 100)                      # textbook: [0.404, 0.596]
    assert (round(lo, 3), round(hi, 3)) == (0.404, 0.596)
    lo, hi = newcombe_diff(0.5, 100, 0.5, 100)
    assert lo < 0 < hi and abs(lo + hi) < 1e-12


def test_bs_depth_and_inversion_roundtrip():
    tasks = load_whowhen(FIX)
    assert bs_depth_to_gold(6, 2) == 2 and bs_depth_to_gold(5, 0) == 3 and bs_depth_to_gold(1, 0) == 0
    q = 0.7
    target = np.mean([q ** bs_depth_to_gold(t.n_steps, t.mistake_step) for t in tasks])
    assert bs_implied_q(tasks, target) == pytest.approx(q, abs=1e-6)
    # the real protocol code reproduces the analytic accuracy
    assert bs_check_with_protocol_code(tasks, q, reps=400, seed=1) == pytest.approx(target, abs=0.04)


def test_sbs_probs_limits():
    tasks = load_whowhen(FIX)
    step, agent = sbs_probs(tasks, f=0.0, s=1.0)   # perfect detector, no false alarms
    assert step == pytest.approx(1.0) and agent == pytest.approx(1.0)
    step, _ = sbs_probs(tasks, f=1.0, s=1.0)       # always flags step 0
    assert step == pytest.approx(np.mean([t.mistake_step == 0 for t in tasks]))


def test_instability_interpretation():
    sd, se = instability_from_dover(spread="sd"), instability_from_dover(spread="se")
    assert se["lam"] == pytest.approx(3 * sd["lam"])  # SE reading triples lambda
    assert sd["lo"] < sd["lam"] < sd["hi"] and sd["df"] == 24


def test_projection_model_recovers_calibration():
    tasks = load_whowhen(FIX) * 40                  # 240 tasks, enough for a mean check
    ev = {"instability_sd": {"lam": 0.5, "lo": 0.3, "hi": 0.9, "df": 24}}
    rng = np.random.default_rng(0)
    prm = dict(lam=0.5, omega=0.5, mu={"AG": (0.6, 0.3), "HC": (0.6, 0.3)})
    m = metrics_for(simulate(tasks, prm, rng, K=6), K_main=6, curve=False)
    assert m["agent"]["acc"] == pytest.approx(0.6, abs=0.05)
    # correctness flips between two samples have expectation 2*lambda*mu*(1-mu); label flips are at least that
    assert m["agent"]["D"] >= 2 * 0.5 * 0.6 * 0.4 - 0.05
    assert draw_params(rng, ev)["lam"] <= 0.99
