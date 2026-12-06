"""Judge-Reliability: how stable are LLM judges at failure attribution?

Measures how often an LLM judge's verdict (responsible agent + decisive step)
changes when the judge model, attribution protocol, sample, or log format
changes, on the Who&When benchmark.
"""

__version__ = "1.0.0"

# Bump whenever prompt wording or formatting changes. Every saved verdict
# records this value so results produced with different prompts are never
# silently mixed.
PROMPT_VERSION = "p1"
