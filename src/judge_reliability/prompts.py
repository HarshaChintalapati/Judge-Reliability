"""Log formats and prompt templates for the three attribution protocols.

Two log formats (the "format" factor):

* ``raw``      -- each step rendered as ``"<agent>: <content>"`` with no index.
                  This is how the released Who&When code renders logs for the
                  all-at-once and binary-search protocols.
* ``numbered`` -- each step rendered as ``"Step <k> - <agent>: <content>"``
                  (0-indexed, matching the Who&When labels) plus a one-line
                  labelling reminder. DoVer (Ma et al., 2025, App. A) reports
                  that explicit step indices plus a reminder raise step accuracy.

Prompts are our own wording of the structure of the released Who&When prompts
(same inputs, same requested output fields). Each prompt is returned as a list
of text blocks so that a stable prefix (instructions + log) can be cached by the
provider; the question about the log always comes last.
"""

from __future__ import annotations

from dataclasses import dataclass

from .data import Task

FORMATS = ("raw", "numbered")

SYSTEM = "You are a helpful assistant skilled in analyzing conversations."

REMINDER = ("Note: steps are numbered from 0 exactly as labelled above ('Step k'). "
            "When you report a step, use that label's number.")


def render_step(task: Task, i: int, fmt: str) -> str:
    s = task.steps[i]
    if fmt == "raw":
        return f"{s.agent}: {s.content}"
    if fmt == "numbered":
        return f"Step {i} - {s.agent}: {s.content}"
    raise ValueError(f"unknown format {fmt!r}")


def _header(task: Task, with_gt: bool) -> str:
    lines = ["You are an AI assistant tasked with analyzing a multi-agent conversation "
             "history produced while solving a real-world problem.",
             f"The problem is: {task.question}"]
    if with_gt:
        lines.append(f"The correct answer for the problem is: {task.ground_truth}")
    return "\n".join(lines)


@dataclass
class Prompt:
    system: str
    blocks: list[str]          # user-message text blocks, in order
    cache_after: int | None    # index of the last block of the cacheable prefix


def all_at_once(task: Task, fmt: str, with_gt: bool) -> Prompt:
    log = "\n".join(render_step(task, i, fmt) for i in range(task.n_steps))
    head = (_header(task, with_gt) + "\nIdentify which agent made an error, at which step, "
            "and why.\nHere is the conversation:\n" + log)
    if fmt == "numbered":
        head += "\n" + REMINDER
    ask = ("Based on this conversation, predict:\n"
           "1. The name of the agent whose mistake is most directly responsible for the wrong "
           "solution. If no agent makes an obvious mistake, still choose one single agent. "
           "Output the agent name exactly as it appears in the conversation.\n"
           "2. The step at which that agent first made the mistake.\n"
           "3. The reason for your prediction.\n"
           "Answer in exactly this format:\n"
           "Agent Name: (your prediction)\n"
           "Step Number: (your prediction)\n"
           "Reason for Mistake: (your reason)")
    return Prompt(SYSTEM, [head, ask], cache_after=0)


def binary_search(task: Task, fmt: str, with_gt: bool, start: int, end: int) -> Prompt:
    mid = start + (end - start) // 2
    seg = "\n".join(render_step(task, i, fmt) for i in range(start, end + 1))
    head = (_header(task, with_gt) +
            f"\nBelow is the segment of the conversation from step {start} to step {end} "
            "(steps are counted from 0 at the start of the full conversation):\n" + seg)
    if fmt == "numbered":
        head += "\n" + REMINDER
    ask = (f"The most critical mistake that led to the failure lies either in the upper half "
           f"(steps {start} to {mid}) or in the lower half (steps {mid + 1} to {end}) of this "
           "segment. Which half contains it? Answer only 'upper half' or 'lower half'.")
    return Prompt(SYSTEM, [head, ask], cache_after=0)


def step_by_step(task: Task, fmt: str, with_gt: bool, idx: int) -> Prompt:
    """Prompt for step ``idx``. Blocks: header, one block per step 0..idx, question.

    Every step is its own block and the cache breakpoint sits on step ``idx``, so
    call ``idx`` reuses the cached prefix written by call ``idx-1``.
    """
    head = _header(task, with_gt) + "\nHere is the conversation history up to the current step:"
    steps = [render_step(task, i, fmt) for i in range(idx + 1)]
    ask_parts = []
    if fmt == "numbered":
        ask_parts.append(REMINDER)
    ask_parts.append(
        f"The most recent step (step {idx}) was taken by '{task.steps[idx].agent}'. "
        "Decide whether this most recent action contains an error that could derail the "
        "problem-solving process or lead to an incorrect final answer. Do not be overly "
        "critical: flag only errors that matter for the outcome.\n"
        "Respond only in this format:\n1. Yes/No.\n2. Reason: [your explanation]")
    blocks = [head] + steps + ["\n".join(ask_parts)]
    return Prompt(SYSTEM, blocks, cache_after=len(blocks) - 2)
