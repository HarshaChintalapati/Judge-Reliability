"""The three Who&When attribution protocols.

* all_at_once   -- one call; the judge names the agent and the step.
* binary_search -- repeatedly asks which half of the current segment holds the
                   decisive mistake until one step remains (about log2(n) calls).
* step_by_step  -- walks the log from step 0 and asks, for each step, whether it
                   is the decisive mistake; stops at the first "yes".

As in the released code, the binary-search and step-by-step protocols take the
agent from the step they land on, and an unparseable binary-search reply is
resolved by a coin flip (seeded here, so it is reproducible and counted).
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass, field

from . import prompts as P
from .data import Task
from .judges import CallResult, Judge
from .parse import parse_all_at_once, parse_half, parse_yes_no

PROTOCOLS = ("all_at_once", "binary_search", "step_by_step")


@dataclass
class Verdict:
    agent: str | None
    step: int | None
    calls: list[dict] = field(default_factory=list)
    notes: dict = field(default_factory=dict)

    @property
    def cost_usd(self) -> float:
        return sum(c["cost_usd"] for c in self.calls)


def _sha(prompt: P.Prompt) -> str:
    h = hashlib.sha256(prompt.system.encode())
    for b in prompt.blocks:
        h.update(b"\x00" + b.encode())
    return h.hexdigest()[:16]


def _record(prompt: P.Prompt, r: CallResult, **extra) -> dict:
    d = asdict(r)
    d["prompt_sha"] = _sha(prompt)
    d.update(extra)
    return d


def run_all_at_once(task: Task, judge: Judge, fmt: str, with_gt: bool, seed: int,
                    max_tokens: int) -> Verdict:
    prompt = P.all_at_once(task, fmt, with_gt)
    r = judge.call(prompt, max_tokens, seed, {"task": task, "fmt": fmt, "kind": "all_at_once"})
    agent, step = parse_all_at_once(r.text)
    notes = {"parse_failed": agent is None}
    if step is not None and not (0 <= step < task.n_steps):
        notes["step_out_of_range"] = True
    return Verdict(agent, step, [_record(prompt, r)], notes)


def run_binary_search(task: Task, judge: Judge, fmt: str, with_gt: bool, seed: int,
                      max_tokens: int) -> Verdict:
    rng = random.Random(seed * 1_000_003 + 17)
    start, end = 0, task.n_steps - 1
    calls, coin_flips = [], 0
    while start < end:
        mid = start + (end - start) // 2
        prompt = P.binary_search(task, fmt, with_gt, start, end)
        meta = {"task": task, "fmt": fmt, "kind": "binary_search", "start": start, "end": end, "mid": mid}
        r = judge.call(prompt, max_tokens, seed, meta)
        half = parse_half(r.text)
        if half is None:
            coin_flips += 1
            half = "upper" if rng.random() < 0.5 else "lower"
        calls.append(_record(prompt, r, start=start, end=end, half=half))
        if half == "upper":
            end = mid
        else:
            start = min(mid + 1, end)
    agent = task.steps[start].agent if task.n_steps else None
    return Verdict(agent, start if task.n_steps else None, calls, {"coin_flips": coin_flips})


def run_step_by_step(task: Task, judge: Judge, fmt: str, with_gt: bool, seed: int,
                     max_tokens: int) -> Verdict:
    calls, unparsed = [], 0
    for idx in range(task.n_steps):
        prompt = P.step_by_step(task, fmt, with_gt, idx)
        meta = {"task": task, "fmt": fmt, "kind": "step_by_step", "idx": idx}
        r = judge.call(prompt, max_tokens, seed, meta)
        yes = parse_yes_no(r.text)
        unparsed += yes is None
        calls.append(_record(prompt, r, idx=idx, yes=yes))
        if yes:
            return Verdict(task.steps[idx].agent, idx, calls, {"unparsed": unparsed})
    return Verdict(None, None, calls, {"unparsed": unparsed, "no_error_found": True})


RUNNERS = {"all_at_once": run_all_at_once, "binary_search": run_binary_search,
           "step_by_step": run_step_by_step}


def run_protocol(name: str, task: Task, judge: Judge, fmt: str, with_gt: bool, seed: int,
                 max_tokens: int = 1024) -> Verdict:
    return RUNNERS[name](task, judge, fmt, with_gt, seed, max_tokens)
