"""Checkpointed grid runner.

One JSONL file per grid cell:

    <out_dir>/gt<0|1>/<judge>/<protocol>/<format>/s<sample>.jsonl

Each line is one verdict for one task, with every underlying API call (reply
text, prompt hash, tokens, cache use, returned model ID, latency, cost). A rerun
skips tasks that already have a successful verdict for the same prompt version,
so an interrupted run resumes where it stopped, and raising ``samples`` in a
config reuses the samples that already exist.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from . import PROMPT_VERSION, __version__
from .config import RunConfig, load_judges
from .data import load_whowhen
from .judges import make_judge
from .parse import canonical_agent, normalize_agent
from .protocols import run_protocol


def cell_path(out_dir: Path, gt: bool, judge: str, protocol: str, fmt: str, sample: int) -> Path:
    return out_dir / f"gt{int(gt)}" / judge / protocol / fmt / f"s{sample:02d}.jsonl"


def unit_seed(task_id: str, sample: int) -> int:
    return int(hashlib.sha256(f"{task_id}|{sample}".encode()).hexdigest()[:8], 16)


def done_task_ids(path: Path) -> set[str]:
    done = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut off by a crash; that task is simply redone
                if r.get("error") is None and r.get("prompt_version") == PROMPT_VERSION:
                    done.add(r["task_id"])
    return done


def _check_keys(specs):
    need = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
    missing = sorted({need[s.provider] for s in specs if s.provider in need and not os.environ.get(need[s.provider])})
    if missing:
        sys.exit(f"Missing environment variable(s): {', '.join(missing)}")


def run(cfg: RunConfig, limit: int | None = None, quiet: bool = False) -> dict:
    judges = load_judges(cfg.resolve(cfg.judges_file))
    specs = [judges[j] for j in cfg.judges]
    _check_keys(specs)
    tasks = load_whowhen(cfg.resolve(cfg.data_dir), cfg.subsets, limit=limit or cfg.limit)
    out_dir = cfg.resolve(cfg.out_dir)
    clients = {s.name: make_judge(s) for s in specs}

    units = []
    for sample in range(cfg.sample_offset, cfg.sample_offset + cfg.samples):
        for protocol in cfg.protocols:
            for fmt in cfg.formats:
                for judge in cfg.judges:
                    path = cell_path(out_dir, cfg.with_ground_truth, judge, protocol, fmt, sample)
                    done = done_task_ids(path)
                    units += [(judge, protocol, fmt, sample, t, path) for t in tasks if t.task_id not in done]

    total, spent, errors, finished = len(units), 0.0, 0, 0
    lock, stop = threading.Lock(), threading.Event()
    t0 = time.time()
    if not quiet:
        print(f"[{cfg.name}] {total} verdicts to run "
              f"({len(tasks)} tasks; already-saved verdicts are skipped)", flush=True)

    def work(u):
        judge, protocol, fmt, sample, task, path = u
        if stop.is_set():
            return None
        seed = unit_seed(task.task_id, sample)
        rec = {"task_id": task.task_id, "subset": task.subset, "judge": judge,
               "model_requested": judges[judge].model, "protocol": protocol, "fmt": fmt,
               "sample": sample, "with_gt": cfg.with_ground_truth, "seed": seed,
               "gold_agent": normalize_agent(task.mistake_agent), "gold_step": task.mistake_step,
               "n_steps": task.n_steps, "prompt_version": PROMPT_VERSION, "code_version": __version__,
               "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        try:
            v = run_protocol(protocol, task, clients[judge], fmt, cfg.with_ground_truth, seed,
                             cfg.max_output_tokens)
            rec.update(pred_agent_raw=v.agent, pred_agent=canonical_agent(v.agent, task.agents),
                       pred_step=v.step, notes=v.notes, n_calls=len(v.calls),
                       input_tokens=sum(c["input_tokens"] for c in v.calls),
                       output_tokens=sum(c["output_tokens"] for c in v.calls),
                       cache_read_tokens=sum(c["cache_read_tokens"] for c in v.calls),
                       cache_write_tokens=sum(c["cache_write_tokens"] for c in v.calls),
                       cost_usd=v.cost_usd,
                       models_returned=sorted({c["model_returned"] for c in v.calls}),
                       calls=v.calls, error=None)
        except Exception as e:  # noqa: BLE001 - recorded and retried on the next run
            rec.update(error=f"{type(e).__name__}: {e}"[:500], cost_usd=0.0)
        return rec, path

    with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
        futures = [pool.submit(work, u) for u in units]
        for fut in as_completed(futures):
            res = fut.result()
            if res is None:
                continue
            rec, path = res
            with lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                spent += rec.get("cost_usd", 0.0)
                errors += rec["error"] is not None
                finished += 1
                if cfg.max_cost_usd is not None and spent >= cfg.max_cost_usd and not stop.is_set():
                    stop.set()
                    print(f"[{cfg.name}] budget cap ${cfg.max_cost_usd:.2f} reached; stopping. "
                          "Rerun to continue.", flush=True)
                if not quiet and (finished % 50 == 0 or finished == total):
                    print(f"[{cfg.name}] {finished}/{total} done, ${spent:.2f} spent, "
                          f"{errors} errors, {time.time() - t0:.0f}s", flush=True)
    summary = {"config": cfg.name, "planned": total, "finished": finished, "errors": errors,
               "cost_usd": round(spent, 4), "seconds": round(time.time() - t0, 1)}
    if not quiet:
        print(json.dumps(summary), flush=True)
    return summary
