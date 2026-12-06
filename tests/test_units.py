"""Unit tests: loading, prompts, parsing, protocols, metrics."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from judge_reliability import prompts as P
from judge_reliability.config import load_judges
from judge_reliability.data import load_whowhen
from judge_reliability.judges import CallResult, Judge, JudgeSpec, cost_of
from judge_reliability.metrics import (bootstrap_mean, factor_disagreement_per_task, fleiss_kappa,
                                       majority, runs_needed_curve)
from judge_reliability.parse import (canonical_agent, normalize_agent, parse_all_at_once, parse_half,
                                     parse_yes_no)
from judge_reliability.protocols import run_protocol
from judge_reliability.validate import FLEISS_EXAMPLE

FIX = Path(__file__).parent / "fixtures" / "whowhen_mini"


@pytest.fixture(scope="module")
def tasks():
    return load_whowhen(FIX)


# ------------------------------------------------------------------ data + prompts
def test_load_fixture(tasks):
    assert [t.task_id for t in tasks] == ["AG-1", "AG-2", "AG-3", "AG-4", "HC-1", "HC-2"]
    gym = tasks[0]
    assert gym.n_steps == 4 and gym.mistake_step == 0 and gym.mistake_agent == "Planner"
    assert gym.agents == ("Planner", "Searcher", "Checker")
    assert tasks[4].steps[0].agent == "Orchestrator (thought)"  # Hand-Crafted reads `role`


def test_formats(tasks):
    t = tasks[0]
    raw = P.all_at_once(t, "raw", True)
    num = P.all_at_once(t, "numbered", True)
    assert "Step 0 - Planner:" not in raw.blocks[0] and "Planner: Search gyms" in raw.blocks[0]
    assert "Step 0 - Planner:" in num.blocks[0] and P.REMINDER in num.blocks[0]
    assert "IronWorks" in raw.blocks[0]
    assert "IronWorks" not in P.all_at_once(t, "raw", False).blocks[0]


def test_step_by_step_prompt_is_cache_friendly(tasks):
    t = tasks[2]
    p3, p4 = P.step_by_step(t, "raw", True, 3), P.step_by_step(t, "raw", True, 4)
    assert p4.blocks[: p3.cache_after + 1] == p3.blocks[: p3.cache_after + 1]  # growing shared prefix
    assert p4.cache_after == 5 and len(p4.blocks) == 7


# ------------------------------------------------------------------------- parsing
@pytest.mark.parametrize("text,agent,step", [
    ("Agent Name: Planner\nStep Number: 0\nReason for Mistake: x", "Planner", 0),
    ("**Agent Name:** WebSurfer\n**Step Number:** Step 12", "WebSurfer", 12),
    ("agent name - Checker.\nstep number: 3", "Checker", 3),
    ("I am not sure.", None, None),
])
def test_parse_all_at_once(text, agent, step):
    assert parse_all_at_once(text) == (agent, step)


def test_parse_half_and_yes_no():
    assert parse_half("Upper half.") == "upper"
    assert parse_half("It is the lower half, not the upper half") == "lower"
    assert parse_half("neither") is None
    assert parse_yes_no("1. Yes.\n2. Reason: ...") is True
    assert parse_yes_no("**No.** The step is fine") is False
    assert parse_yes_no("Maybe") is None


def test_agent_normalisation():
    assert normalize_agent("Orchestrator (-> WebSurfer)") == "orchestrator"
    assert canonical_agent("web surfer", ["WebSurfer", "Assistant"]) == "websurfer"
    assert canonical_agent("", ["A"]) == "<none>"


# ------------------------------------------------------------------------ protocols
class Scripted(Judge):
    """Replies from a fixed list; records how many calls were made."""

    def __init__(self, replies):
        super().__init__(JudgeSpec("scripted", "mock", "s"))
        self.replies, self.n = list(replies), 0

    def _call(self, prompt, max_tokens, seed, meta):
        self.n += 1
        return CallResult(self.replies.pop(0), "scripted", 10, 2)


def test_binary_search_path(tasks):
    t = tasks[2]  # 6 steps: [0..5] -upper-> [0..2] -lower-> [2..2]
    j = Scripted(["upper half", "lower half"])
    v = run_protocol("binary_search", t, j, "raw", True, seed=1)
    assert (v.step, v.agent) == (2, "Summarizer") and j.n == 2
    assert [(c["start"], c["end"], c["half"]) for c in v.calls] == [(0, 5, "upper"), (0, 2, "lower")]


def test_binary_search_coin_flip_is_seeded(tasks):
    t = tasks[2]
    a = run_protocol("binary_search", t, Scripted(["??"] * 5), "raw", True, seed=7)
    b = run_protocol("binary_search", t, Scripted(["??"] * 5), "raw", True, seed=7)
    assert a.step == b.step and a.notes["coin_flips"] == len(a.calls)


def test_step_by_step_stops_at_first_yes(tasks):
    t = tasks[2]
    j = Scripted(["1. No.", "1. No.", "1. Yes. 2. Reason: misread"])
    v = run_protocol("step_by_step", t, j, "numbered", True, seed=1)
    assert (v.step, v.agent, j.n) == (2, "Summarizer", 3)
    j2 = Scripted(["1. No."] * 6)
    v2 = run_protocol("step_by_step", t, j2, "raw", True, seed=1)
    assert v2.step is None and v2.notes["no_error_found"] and j2.n == 6


def test_cost():
    spec = load_judges()["haiku-5.5"]
    r = CallResult("x", "m", input_tokens=50_000, output_tokens=10_000, cache_read_tokens=20_000)
    assert math.isclose(cost_of(spec, r), (50_000 * 0.10 + 10_000 * 0.50 + 20_000 * 0.01) / 1e6)
    big = CallResult("x", "m", input_tokens=150_000, output_tokens=0)
    assert math.isclose(cost_of(spec, big), 150_000 * 0.50 / 1e6)  # long-context price


# -------------------------------------------------------------------------- metrics
def test_fleiss_kappa_worked_example():
    assert round(fleiss_kappa(FLEISS_EXAMPLE), 3) == 0.210
    assert fleiss_kappa(np.array([[3, 0], [0, 3], [3, 0]])) == pytest.approx(1.0)


def test_majority_tie_goes_to_first():
    assert majority(["b", "a", "a", "b"]) == "b"
    assert majority(["c", "a", "a"]) == "a"


def _df(rows):
    return pd.DataFrame(rows, columns=["task_id", "judge", "protocol", "fmt", "sample", "agent_v"])


def test_factor_disagreement_exact():
    # Task 1: sample labels raw = [A, A, B], numbered = [B, B, B].
    rows = [(1, "j", "p", "raw", s, x) for s, x in enumerate("AAB")]
    rows += [(1, "j", "p", "numbered", s, x) for s, x in enumerate("BBB")]
    df = _df(rows)
    seed = factor_disagreement_per_task(df, "sample", "agent").iloc[0]
    # within raw: 3 pairs, 2 disagree; within numbered: 3 pairs, 0 disagree -> 2/6
    assert seed["D"] == pytest.approx(2 / 6)
    fmt = factor_disagreement_per_task(df, "fmt", "agent").iloc[0]
    # cross pairs: 9, agreeing = 1 (B) * 3 = 3 -> D = 6/9; within over same group = 2/6
    assert fmt["D"] == pytest.approx(6 / 9)
    assert fmt["excess"] == pytest.approx(6 / 9 - 2 / 6)


def test_bootstrap_mean_constant():
    r = bootstrap_mean(np.ones(50) * 0.3)
    assert r["mean"] == pytest.approx(0.3) and r["lo"] == pytest.approx(0.3) and r["n"] == 50


def test_runs_needed_curve_properties():
    rng = np.random.default_rng(0)
    rows = []
    for t in range(30):
        labs = rng.choice(["A", "B", "C"], size=20, p=[0.6, 0.3, 0.1])
        rows += [(t, "j", "p", "f", s, x) for s, x in enumerate(labs)]
    c = runs_needed_curve(_df(rows), "agent", n_perm=50)
    assert len(c) == 20 and c["settled"].iloc[-1] == pytest.approx(1.0)
    assert c["settled"].iloc[0] < c["settled"].iloc[-1]
