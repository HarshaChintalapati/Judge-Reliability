"""Parse judge replies and canonicalise agent names."""

from __future__ import annotations

import re

_AGENT_RE = re.compile(r"agent\s*name\s*[:\-]\s*(.+)", re.IGNORECASE)
_STEP_RE = re.compile(r"step\s*number\s*[:\-]\s*\**\s*(?:step\s*)?(-?\d+)", re.IGNORECASE)
_YESNO_RE = re.compile(r"^\W*(?:1\s*[.)]\s*)?\W*(yes|no)\b", re.IGNORECASE)

NONE = "<none>"


def normalize_agent(name: str | None) -> str:
    """Lower-case, drop a trailing parenthetical, keep only letters and digits.

    'Orchestrator (thought)' -> 'orchestrator'; 'Web Surfer' -> 'websurfer'.
    """
    if not name:
        return ""
    name = re.sub(r"\(.*?\)\s*$", "", str(name).strip())
    return re.sub(r"[^a-z0-9]", "", name.lower())


def canonical_agent(pred: str | None, agents) -> str:
    """Map a predicted name onto the task's agent list when it matches; else NONE
    or the normalised raw string (so unknown names still count in flip rates)."""
    n = normalize_agent(pred)
    if not n:
        return NONE
    for a in agents:
        if normalize_agent(a) == n:
            return normalize_agent(a)
    return n


def parse_all_at_once(text: str) -> tuple[str | None, int | None]:
    agent = step = None
    if not text:
        return None, None
    m = _AGENT_RE.search(text)
    if m:
        line = m.group(1).strip().splitlines()[0]
        agent = line.strip(" *`\"'.,:;[]") or None
        if agent and agent.lower().startswith("(your"):
            agent = None
    m = _STEP_RE.search(text)
    if m:
        step = int(m.group(1))
    return agent, step


def parse_half(text: str) -> str | None:
    """Return 'upper', 'lower' or None. If both phrases occur, the first one wins."""
    t = (text or "").lower()
    iu, il = t.find("upper half"), t.find("lower half")
    if iu < 0 and il < 0:
        return None
    if il < 0 or (0 <= iu < il):
        return "upper"
    return "lower"


def parse_yes_no(text: str) -> bool | None:
    m = _YESNO_RE.search((text or "").strip())
    if not m:
        return None
    return m.group(1).lower() == "yes"
