"""Load the Who&When benchmark into typed Task objects.

Who&When (Zhang et al., ICML 2025) ships one JSON file per failed run:

    Who&When/Algorithm-Generated/<n>.json   (126 runs, CaptainAgent)
    Who&When/Hand-Crafted/<n>.json          (58 runs, e.g. Magentic-One)

Each file has: question, ground_truth, history (list of {content, role, name}),
mistake_agent, mistake_step (stored as a string), mistake_reason.

Following the released Who&When code, the acting agent of a step is read from
``role`` for Hand-Crafted logs and from ``name`` for Algorithm-Generated logs.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

SUBSETS = ("Algorithm-Generated", "Hand-Crafted")
_SUBSET_PREFIX = {"Algorithm-Generated": "AG", "Hand-Crafted": "HC"}


@dataclass(frozen=True)
class Step:
    index: int
    agent: str
    content: str


@dataclass(frozen=True)
class Task:
    task_id: str
    subset: str
    question: str
    ground_truth: str
    steps: tuple[Step, ...]
    mistake_agent: str
    mistake_step: int | None
    mistake_reason: str = ""
    agents: tuple[str, ...] = field(default_factory=tuple)

    @property
    def n_steps(self) -> int:
        return len(self.steps)


def _numeric_key(p: Path):
    m = re.match(r"(\d+)", p.stem)
    return (0, int(m.group(1)), p.stem) if m else (1, 0, p.stem)


def _parse_step(value) -> int | None:
    if value is None:
        return None
    m = re.search(r"-?\d+", str(value))
    return int(m.group(0)) if m else None


def task_from_record(rec: dict, subset: str, stem: str) -> Task:
    agent_key = "role" if subset == "Hand-Crafted" else "name"
    steps = []
    for i, entry in enumerate(rec.get("history", []) or []):
        agent = entry.get(agent_key) or entry.get("name") or entry.get("role") or "Unknown Agent"
        steps.append(Step(index=i, agent=str(agent), content=str(entry.get("content", ""))))
    agents = tuple(dict.fromkeys(s.agent for s in steps))
    return Task(
        task_id=f"{_SUBSET_PREFIX.get(subset, subset)}-{stem}",
        subset=subset,
        question=str(rec.get("question", "")),
        ground_truth=str(rec.get("ground_truth", "")),
        steps=tuple(steps),
        mistake_agent=str(rec.get("mistake_agent", "")),
        mistake_step=_parse_step(rec.get("mistake_step")),
        mistake_reason=str(rec.get("mistake_reason", "")),
        agents=agents,
    )


def load_whowhen(root: str | Path, subsets=SUBSETS, limit: int | None = None,
                 task_ids: list[str] | None = None) -> list[Task]:
    """Load tasks from ``root/<subset>/*.json`` in a stable numeric order."""
    root = Path(root)
    tasks: list[Task] = []
    for subset in subsets:
        d = root / subset
        if not d.is_dir():
            raise FileNotFoundError(
                f"Missing {d}. Run scripts/get_data.sh first (see README, 'Reproduction procedure').")
        for p in sorted(d.glob("*.json"), key=_numeric_key):
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
            tasks.append(task_from_record(rec, subset, p.stem))
    if task_ids is not None:
        wanted = set(task_ids)
        tasks = [t for t in tasks if t.task_id in wanted]
    if limit is not None:
        tasks = tasks[:limit]
    return tasks


def dataset_fingerprint(root: str | Path, subsets=SUBSETS) -> str:
    """SHA-256 over all task files (names + bytes), to pin the exact data used."""
    h = hashlib.sha256()
    root = Path(root)
    for subset in subsets:
        for p in sorted((root / subset).glob("*.json"), key=_numeric_key):
            h.update(f"{subset}/{p.name}\n".encode())
            h.update(p.read_bytes())
    return h.hexdigest()
