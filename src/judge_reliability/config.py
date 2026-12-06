"""YAML configuration: judge registry and experiment grids."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .judges import JudgeSpec

# Relative paths in configs and CLI defaults are resolved against the current working
# directory, so run `jr` from the repository root (as the README does).


def load_judges(path: str | Path = "configs/judges.yaml") -> dict[str, JudgeSpec]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return {name: JudgeSpec(name=name, **vals) for name, vals in raw.items()}


@dataclass
class RunConfig:
    name: str
    judges: list[str]
    protocols: list[str]
    formats: list[str]
    samples: int
    data_dir: str = "data/whowhen"
    subsets: list[str] = field(default_factory=lambda: ["Algorithm-Generated", "Hand-Crafted"])
    with_ground_truth: bool = True
    max_output_tokens: int = 1024
    concurrency: int = 8
    max_cost_usd: float | None = None
    out_dir: str = "results/raw"
    sample_offset: int = 0
    limit: int | None = None
    judges_file: str = "configs/judges.yaml"

    @classmethod
    def load(cls, path: str | Path) -> "RunConfig":
        with open(path, encoding="utf-8") as f:
            return cls(**yaml.safe_load(f))

    def resolve(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else Path.cwd() / q
