"""End-to-end: runner -> checkpoint/resume -> analysis, with synthetic judges."""

import json
from pathlib import Path

import pandas as pd

from judge_reliability.analysis import analyze
from judge_reliability.config import RunConfig
from judge_reliability.mpbench import build_overlap
from judge_reliability.runner import run

FIX = Path(__file__).parent / "fixtures" / "whowhen_mini"


def _cfg(tmp, samples=3):
    return RunConfig(name="t", judges=["mock-a", "mock-b"], protocols=["all_at_once", "binary_search", "step_by_step"],
                     formats=["raw", "numbered"], samples=samples, data_dir=str(FIX),
                     out_dir=str(tmp / "raw"), concurrency=2)


def test_run_resume_and_analyze(tmp_path):
    s1 = run(_cfg(tmp_path), quiet=True)
    assert s1["planned"] == 2 * 3 * 2 * 3 * 6 and s1["errors"] == 0
    # Rerun: everything is checkpointed, nothing is redone.
    assert run(_cfg(tmp_path), quiet=True)["planned"] == 0
    # More samples: only the new ones run.
    assert run(_cfg(tmp_path, samples=4), quiet=True)["planned"] == 2 * 3 * 2 * 1 * 6

    f = tmp_path / "raw/gt1/mock-a/step_by_step/numbered/s00.jsonl"
    rec = json.loads(f.read_text().splitlines()[0])
    assert rec["n_calls"] == len(rec["calls"]) >= 1 and rec["models_returned"] == ["mock-a"]
    assert {"prompt_sha", "input_tokens", "latency_s", "cost_usd"} <= set(rec["calls"][0])

    overlap = tmp_path / "overlap.csv"
    pd.DataFrame({"task_id": ["AG-1", "AG-2", "AG-3", "HC-1", "HC-2"],
                  "unanimous": [True, True, False, False, False],
                  "graded_agreement": [1.0, 1.0, 0.3, 0.5, 0.2]}).to_csv(overlap, index=False)
    s = analyze(tmp_path / "raw", FIX, tmp_path / "out", overlap, B=100, curve_min_samples=4)
    assert s["status"] == "ok" and s["verdicts"] == 2 * 3 * 2 * 4 * 6
    out = tmp_path / "out"
    for name in ["accuracy.csv", "factors.csv", "self_agreement.csv", "kappa.csv", "majority_vote.csv",
                 "runs_needed.csv", "noise_vs_ambiguity.json", "content_blind.csv", "numbers.tex",
                 "fig_factors.pdf", "fig_runs_needed.pdf"]:
        assert (out / name).exists(), name
    fac = pd.read_csv(out / "factors.csv")
    assert set(fac["factor"]) == {"sample", "fmt", "protocol", "judge"}
    assert fac["D"].between(0, 1).all()
    tex = (out / "numbers.tex").read_text()
    assert r"\jrset{fac/judge/agent/D}" in tex and r"\jrset{amb/agent/nu}{2}" in tex


def test_mpbench_overlap(tmp_path):
    ann = tmp_path / "mp" / "annotated"
    src = json.loads((FIX / "Algorithm-Generated" / "1.json").read_text())
    for a, fails in {"1": [0], "2": [0, 2], "3": [1]}.items():
        hist = [dict(content=h["content"], role=h.get("name"), step=i, fail_annotation=int(i in fails))
                for i, h in enumerate(src["history"])]
        d = ann / a / "automatic"
        d.mkdir(parents=True)
        (d / "x.json").write_text(json.dumps({"question": src["question"], "history": hist}))
    df, stats = build_overlap(tmp_path / "mp", FIX)
    assert stats["matched"] == 1 and stats["disputed"] == 1
    row = df.iloc[0]
    assert row["task_id"] == "AG-1" and not row["unanimous"]
    assert (row["ann1_first"], row["ann2_first"], row["ann3_first"]) == (0, 0, 1)
