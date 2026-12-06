"""Judge clients: OpenAI, Anthropic, and a deterministic mock for tests.

Every call returns a ``CallResult`` with the text, the model ID the provider
says it served (so silent model updates are visible), token usage including
cache reads/writes, latency, and cost computed from ``configs/judges.yaml``.
"""

from __future__ import annotations

import hashlib
import os
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .prompts import Prompt


@dataclass
class JudgeSpec:
    name: str
    provider: str                     # "openai" | "anthropic" | "mock"
    model: str
    price_in: float = 0.0             # USD per million uncached input tokens
    price_out: float = 0.0            # USD per million output tokens
    price_cache_read: float = 0.0
    price_cache_write: float = 0.0
    long_threshold: int | None = None  # prompts above this many tokens use the *_long prices
    price_in_long: float | None = None
    price_out_long: float | None = None
    temperature: float | None = None   # None = provider default (sent only if set)
    mock: dict = field(default_factory=dict)


@dataclass
class CallResult:
    text: str
    model_returned: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0


def cost_of(spec: JudgeSpec, r: CallResult) -> float:
    total_in = r.input_tokens + r.cache_read_tokens + r.cache_write_tokens
    p_in, p_out = spec.price_in, spec.price_out
    if spec.long_threshold and total_in > spec.long_threshold:
        p_in = spec.price_in_long or p_in
        p_out = spec.price_out_long or p_out
    return (r.input_tokens * p_in + r.output_tokens * p_out
            + r.cache_read_tokens * spec.price_cache_read
            + r.cache_write_tokens * spec.price_cache_write) / 1e6


class Judge(ABC):
    def __init__(self, spec: JudgeSpec):
        self.spec = spec

    @abstractmethod
    def _call(self, prompt: Prompt, max_tokens: int, seed: int, meta: dict) -> CallResult: ...

    def call(self, prompt: Prompt, max_tokens: int, seed: int, meta: dict | None = None,
             max_retries: int = 6) -> CallResult:
        delay = 2.0
        for attempt in range(max_retries):
            try:
                t0 = time.time()
                r = self._call(prompt, max_tokens, seed, meta or {})
                r.latency_s = time.time() - t0
                r.cost_usd = cost_of(self.spec, r)
                return r
            except Exception as e:  # noqa: BLE001 - classify below
                if attempt == max_retries - 1 or not _retryable(e):
                    raise
                time.sleep(delay + random.random())
                delay = min(delay * 2, 60)
        raise RuntimeError("unreachable")


def _retryable(e: Exception) -> bool:
    name = type(e).__name__
    if name in {"RateLimitError", "APIConnectionError", "APITimeoutError",
                "InternalServerError", "OverloadedError", "ServiceUnavailableError"}:
        return True
    status = getattr(e, "status_code", None)
    return status in {408, 409, 429, 500, 502, 503, 504, 529}


class OpenAIJudge(Judge):
    def __init__(self, spec: JudgeSpec):
        super().__init__(spec)
        import openai
        self.client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    def _call(self, prompt, max_tokens, seed, meta):
        kwargs = dict(model=self.spec.model, max_tokens=max_tokens, seed=seed,
                      messages=[{"role": "system", "content": prompt.system},
                                {"role": "user", "content": "\n".join(prompt.blocks)}])
        if self.spec.temperature is not None:
            kwargs["temperature"] = self.spec.temperature
        resp = self.client.chat.completions.create(**kwargs)
        u = resp.usage
        cached = 0
        details = getattr(u, "prompt_tokens_details", None)
        if details is not None and getattr(details, "cached_tokens", None):
            cached = details.cached_tokens
        return CallResult(text=resp.choices[0].message.content or "",
                          model_returned=resp.model,
                          input_tokens=u.prompt_tokens - cached,
                          output_tokens=u.completion_tokens,
                          cache_read_tokens=cached)


class AnthropicJudge(Judge):
    def __init__(self, spec: JudgeSpec):
        super().__init__(spec)
        import anthropic
        self.client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    def _call(self, prompt, max_tokens, seed, meta):
        content = []
        for i, b in enumerate(prompt.blocks):
            block = {"type": "text", "text": b if i == 0 else "\n" + b}
            if prompt.cache_after is not None and i == prompt.cache_after:
                block["cache_control"] = {"type": "ephemeral"}
            content.append(block)
        kwargs = dict(model=self.spec.model, max_tokens=max_tokens, system=prompt.system,
                      messages=[{"role": "user", "content": content}])
        if self.spec.temperature is not None:  # only for models/SDKs that accept it
            kwargs["extra_body"] = {"temperature": self.spec.temperature}
        resp = self.client.messages.create(**kwargs)
        text = "".join(getattr(b, "text", "") for b in resp.content)
        u = resp.usage
        return CallResult(text=text, model_returned=resp.model,
                          input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                          cache_read_tokens=u.cache_read_input_tokens or 0,
                          cache_write_tokens=u.cache_creation_input_tokens or 0)


def _h(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


class MockJudge(Judge):
    """Deterministic synthetic judge used for tests and the smoke run.

    For each task it holds a latent "preferred" (agent, step): the gold label with
    probability ``skill`` (higher step skill on numbered logs), otherwise a fixed
    wrong one. Each sample returns the preferred answer with probability
    ``1 - noise_t``, where the per-task noise ``noise_t`` is drawn from
    [0, ``max_noise``]. Outputs are synthetic and never reported as results.
    """

    def _latent(self, task, fmt):
        m = self.spec.mock
        rng = random.Random(_h(self.spec.name, task.task_id, "latent"))
        agents = list(task.agents) or [task.mistake_agent]
        wrong = [a for a in agents if a != task.mistake_agent] or agents
        agent = task.mistake_agent if rng.random() < m.get("agent_skill", 0.6) else rng.choice(wrong)
        step_skill = m.get("step_skill", 0.2) + (m.get("numbered_bonus", 0.1) if fmt == "numbered" else 0)
        gold = task.mistake_step if task.mistake_step is not None else 0
        step = gold if rng.random() < step_skill else rng.randrange(task.n_steps)
        noise = rng.random() * m.get("max_noise", 0.4)
        return agent, step, noise

    def _call(self, prompt, max_tokens, seed, meta):
        task, fmt, kind = meta["task"], meta["fmt"], meta["kind"]
        agent, step, noise = self._latent(task, fmt)
        rng = random.Random(_h(self.spec.name, task.task_id, seed, kind, meta.get("idx"),
                               meta.get("start"), fmt))
        n = task.n_steps
        if kind == "all_at_once":
            if rng.random() < noise:
                agent = rng.choice(list(task.agents) or [agent])
                step = rng.randrange(n)
            text = f"Agent Name: {agent}\nStep Number: {step}\nReason for Mistake: synthetic"
        elif kind == "binary_search":
            in_upper = step <= meta["mid"]
            if rng.random() < noise:
                in_upper = not in_upper
            text = "upper half" if in_upper else "lower half"
        elif kind == "step_by_step":
            idx = meta["idx"]
            yes = (idx == step and rng.random() >= noise) or (idx != step and rng.random() < noise / 4)
            text = f"1. {'Yes' if yes else 'No'}.\n2. Reason: synthetic"
        else:
            raise ValueError(kind)
        n_in = sum(len(b) for b in prompt.blocks) // 4
        return CallResult(text=text, model_returned=f"mock-{self.spec.model}",
                          input_tokens=n_in, output_tokens=len(text) // 4)


def make_judge(spec: JudgeSpec) -> Judge:
    return {"openai": OpenAIJudge, "anthropic": AnthropicJudge, "mock": MockJudge}[spec.provider](spec)
