# Judge-Reliability

**How reliable are AI judges at blaming the right agent?**
Group 2: Sai Sri Harsha Chintalapati, Rishabh Gupta, Srikara Thikireddy (Fall 2026).

When a team of LLM agents fails, an LLM *judge* reads the log and names the responsible agent and the decisive step (*failure attribution*). On the Who&When benchmark (Zhang et al., ICML 2025), published accuracies come from **one judge call per task with no error bars**. This repository measures and models how often such verdicts **change** when the judge model, the attribution protocol, the random sample or the log format changes. It reports every number with an interval.

## Status of this submission and evidence types

**No judge API calls were made for the submitted version.** The report and this repository therefore tag every result with its evidence type:

| Tag | Meaning | Where it comes from |
|---|---|---|
| **[M] measured** | Computed by us on the real Who&When files or with our code | `results/evidence`, `results/harness_check` |
| **[P] published** | Reported by Who&When, DoVer, MP-Bench or the Coin Flip Judge, re-analysed by us (intervals, bounds, inversions) | `evidence.py` → `PUBLISHED`, `results/evidence` |
| **[S] synthetic** | Validation of our estimators on data with known truth | `results/validation` |
| **[J] projected** | Calibrated Monte Carlo projection of the unfinished judge runs. **Not measurements of any judge.** | `results/projection` |

`results/analysis/STATUS.md` lists every cell of the planned judge grid as *complete*, *partial* or *NOT RUN*. In this submission every cell is NOT RUN. `bash scripts/run_all.sh` with an API key runs the real judges and rebuilds the report with measured results in place of the projections. Numbers on the results slides of our final presentation were illustrative simulations, and none is used here.

**Headline results**
- **[M]** On the real benchmark files, our code reproduces the planned grid's scale exactly: 70,260 calls, and 354M input tokens against 349M hand-counted in the progress report.
- **[M]** The files show that two entries of Who&When's published *random* baseline are transposed: Algorithm-Generated step is 12.00, not 19.06, and Hand-Crafted agent is 19.06, not 12.00.
- **[P]** Only 4 of the 12 published protocol differences exceed task-sampling noise.
- **[P]** DoVer's repeated runs imply a run-to-run instability λ = 0.57 [0.34, 1.09]. Two identical GPT-4o runs then differ in whether the blamed agent is correct on about 28% of Algorithm-Generated tasks.
- **[J]** One verdict matches the 20-sample majority on 72.5% [60.3, 83.3] of tasks, and about 8 samples are needed for 90% stability.
- **[J]** Majority voting helps agent accuracy (+5.0 points) but not step accuracy.
- **[J]** The 40-vs-80 human-ambiguity test has 80% power only for gaps of 17 points or more.

---

## 1. Repository & frozen version

| Item | Value |
|---|---|
| Repository | https://github.com/HarshaChintalapati/Judge-Reliability |
| Frozen version for grading | GitHub release and tag **`v1.0-final`** (Releases → v1.0-final), created on the commit that uploaded this version. The release page shows its commit hash, and the report's title page names the tag. From the command line, `scripts/freeze.sh` creates the same tag and stamps the hash into the report. |
| Code version | `judge_reliability.__version__ = 1.0.0`, saved in every verdict record (`code_version`) |
| Prompt version | `PROMPT_VERSION = "p1"`, saved in every verdict record; analysis ignores records from other prompt versions |
| Dataset version | Who&When from the authors' repository at commit **`b2bae5c5b06d681d04ea5e9b63b7a30525c04925`**, 126 + 58 files, SHA-256 over all files `e2a8400d3ee899238e18bdcdf6a0df7a40d2d479fb43d1048ba0d0310a876a51`. Recorded in `data/WHOWHEN_SOURCE.txt` and recomputed by `jr evidence` (`results/evidence/evidence.json`). The data is downloaded, not redistributed. |
| Model versions | Requested IDs in `configs/judges.yaml` (`gpt-4o-2024-08-06`, `claude-sonnet-5-5`, `claude-haiku-5-5`). The ID each provider *returns* is logged on every call. |
| Committed outputs | `results/evidence`, `results/validation`, `results/projection`, `results/harness_check/summary.json`, `results/analysis/STATUS.md`, plus `results/raw` once judges are run |
| License | MIT (`LICENSE`) |

```bash
git clone https://github.com/HarshaChintalapati/Judge-Reliability.git
cd Judge-Reliability && git checkout v1.0-final
```

---

## 2. Architecture & execution path

```
configs/*.yaml ──► jr run ──► runner.py ─────────────────────────────► results/raw/gt1/<judge>/<protocol>/<format>/sNN.jsonl
                                │  for each (sample, protocol, format, judge, task) not yet saved:
                                │     protocols.run_protocol()
                                │        ├─ prompts.py   prompt (raw | numbered log), cacheable prefix
                                │        ├─ judges.py    OpenAI / Anthropic / Mock client: retries, cost, returned model ID
                                │        └─ parse.py     reply ➜ agent, step | half | yes/no
                                └─ thread pool, budget cap, append-only JSONL checkpoint
data/whowhen ──► data.py (Task, Step) ──┬──► jr evidence ─► evidence.py   ─► results/evidence   [M] [P]
                                         ├──► jr project  ─► projection.py ─► results/projection [J]
                                         └──► scripts/harness_check.py      ─► results/harness_check [M]
results/raw ──► jr analyze ──► analysis.py + metrics.py ──► results/analysis (tables, figures, numbers.tex, STATUS.md)
jr validate ──► validate.py (synthetic data, same metrics.py) ──► results/validation [S]
report/report.tex ◄─ \input ── every results/**/numbers*.tex  (no number in the PDF is typed by hand)
```

### Path of one verdict

1. **`jr run configs/tier1_haiku.yaml`** (`cli.py` ➜ `runner.run`) loads the grid (`config.RunConfig`), the judge registry (`configs/judges.yaml`) and the 184 tasks (`data.load_whowhen`), and checks that the API keys are set.
2. **Work list.** For every `(sample, protocol, format, judge)` cell the runner opens `results/raw/gt1/<judge>/<protocol>/<format>/sNN.jsonl`. It skips tasks that already have a successful verdict under the current prompt version (`runner.done_task_ids`), so interrupted runs resume and extra samples reuse existing ones.
3. **Protocol** (`protocols.py`):
   - `all_at_once` makes one call and parses `Agent Name:` / `Step Number:`.
   - `binary_search` repeatedly asks which half of `[start, end]` holds the decisive mistake until one step remains. Unparseable replies get a seeded coin flip, counted in `notes`.
   - `step_by_step` asks of step 0, 1, … whether it is the decisive error and stops at the first "yes".
4. **Prompt** (`prompts.py`): logs are rendered `raw` (`agent: content`) or `numbered` (`Step k - agent: content` plus a reminder). Text blocks keep a stable prefix, so Anthropic (via `cache_control`) and OpenAI (automatically) can cache it.
5. **Call** (`judges.py`): retries on 429/5xx. It records the reply, the **returned** model ID, input/output/cache tokens and latency, and computes cost from `configs/judges.yaml`.
6. **Save**: one JSON line per verdict with the canonical predicted agent and step, the gold labels, seed, versions and every call. Writes are appended under a lock. A budget cap stops new work once `max_cost_usd` is reached.
7. **`jr analyze`** computes every statistic in `metrics.py` and writes CSV/JSON tables, figures, `STATUS.md` and `numbers.tex`.

### Module map

| File | Responsibility |
|---|---|
| `src/judge_reliability/data.py` | Who&When loader; agent from `role` (Hand-Crafted) or `name` (Algorithm-Generated) as in the released code; dataset SHA-256 |
| `prompts.py`, `parse.py` | log formats and the three prompt templates; reply parsers; agent-name normalisation (`'Orchestrator (thought)'` ➜ `orchestrator`) |
| `judges.py` | `OpenAIJudge`, `AnthropicJudge`, `MockJudge` (synthetic, for tests), retries, cost |
| `protocols.py`, `runner.py` | the three protocols; grid expansion, checkpoint/resume, thread pool, budget cap |
| `metrics.py`, `analysis.py` | bootstrap CIs over tasks, factor disagreement *D* and excess *Δ*, self-agreement, Fleiss' κ, majority vote, runs-needed curve, noise vs ambiguity; all report outputs |
| `evidence.py` | every published number with its source; Wilson/Newcombe intervals; Fréchet bounds; instability λ from DoVer; inversion of binary-search and step-by-step mechanics on the real logs; real-data scale and cost |
| `projection.py` | calibrated Monte Carlo of the unfinished grid using the same estimators; sensitivity, cross-factor and power studies |
| `validate.py` | estimator validation on synthetic data with known truth |
| `mpbench.py`, `scale.py` | MP-Bench join (unanimous vs disputed); `jr estimate` pre-run cost check |
| `scripts/run_all.sh` | the whole judge experiment in one command (install ➜ data ➜ judges ➜ analysis ➜ spot check ➜ freeze ➜ report) |
| `scripts/get_data.sh`, `harness_check.py`, `spot_check.py`, `freeze.sh` | data download + provenance; runner check on all real logs; 5% verdict spot check; tag + stamp the report |

---

## 3. Environment & dependencies

- **Python 3.13** (tested on 3.13.18, Linux x86_64, 2 CPU cores). Requires ≥ 3.11. No GPU.
- Pinned versions are in `requirements.txt`: numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, matplotlib 3.11.2, PyYAML 6.0.3, statsmodels 0.15.0, openai 3.65.0, anthropic 2.17.0, tiktoken 0.14.0, pytest 9.1.1.
- LaTeX (`pdflatex`, `latexmk`) is needed only to build the report.
- **Network.** The data step needs github.com or raw.githubusercontent.com; `get_data.sh` falls back to per-file download. Token counts use tiktoken's `o200k_base` when its encoding file can be downloaded, otherwise characters/4. In our environment it fell back to characters/4, and the result matched the progress report within 1.4%.
- **API keys** are needed only for real judge runs, set as environment variables: `OPENAI_API_KEY` and/or `ANTHROPIC_API_KEY`. Nothing in §4.1 needs a key.
- **Sampling.** Judges run at provider defaults. GPT-4o defaults to temperature 1.0; the Anthropic SDK 2.17 has no temperature parameter. OpenAI calls pass a per-(task, sample) `seed`.
- **Prices** (USD per million tokens, checked 2026-12-06) are in `configs/judges.yaml`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .     # installs the `jr` command
```

---

## 4. Reproduction procedure

### 4.1 Everything in the submitted report, without API keys (about 15 minutes)

```bash
make test        # 25 unit and end-to-end tests                                   (~5 s)
make data        # Who&When -> data/whowhen + data/WHOWHEN_SOURCE.txt              (~2 s to 1 min)
make evidence    # [M][P] dataset stats, scale/cost, published reanalysis, Fig. 2  (~15 s)
make validate    # [S] estimator validation, Table 2                              (~6 min)
make project     # [J] projection, sensitivity, cross-factor, power, Table 4, Fig. 3 (~8 min)
make harness     # [M] runner over all 184 real logs with synthetic judges         (~3 s)
make smoke       # whole judge pipeline on synthetic judges and fixture logs      (~5 s)
make report      # report/report.pdf
```

Every random step is seeded (validation 0, projection 2026, bootstrap 0), so reruns reproduce every number exactly.

### 4.2 Real judge runs (optional, needs keys)

```bash
export ANTHROPIC_API_KEY=...                   # Claude Haiku 5.5 tier: about $7-13, 1-2 hours unattended
bash scripts/run_all.sh                        # runs, analyses, spot-checks, freezes and rebuilds the report
export OPENAI_API_KEY=...; TIERS="1 2 3" bash scripts/run_all.sh   # add GPT-4o and Sonnet 5.5 (~$100 more)
```

`jr estimate configs/<tier>.yaml` prints calls, tokens and cost before anything is spent. The full grid (`configs/full_grid.yaml`, 70,260 calls) costs about $591 at list price, or $359 with prompt caching (`results/evidence/evidence.json → scale.cost`). For the noise-vs-ambiguity table, put MP-Bench's annotations through `jr mpbench --mpbench <MP-Bench dir>`. That writes `data/mpbench_overlap.csv`; any CSV with columns `task_id, unanimous, graded_agreement` also works.

### 4.3 Where each report item comes from

| Report item | Type | Command | Output |
|---|---|---|---|
| §7.1 dataset statistics, corrected random baseline, scale and cost | [M] | `jr evidence` | `results/evidence/evidence.json` (`content_blind`, `scale`) |
| §7.1 harness check | [M] | `python scripts/harness_check.py` | `results/harness_check/summary.json` |
| Table 2: estimator validation | [S] | `jr validate` | `results/validation/validation.json` |
| Fig. 2 and §7.3: published accuracies with Wilson CIs, distinguishability, disagreement bounds | [P] | `jr evidence` | `fig_published_ci.pdf`, `evidence.json` (`table1`, `table1_diffs`, `judge_bounds`) |
| Table 3: instability λ, format effect, binary-search *q*, step-by-step *f*, *s* | [P]→[M] | `jr evidence` | `evidence.json` (`instability_sd`, `format_effect`, `binary_search`, `step_by_step`) |
| Table 4 and Fig. 3: projections, sensitivity, cross-factor, power | [J] | `jr project` | `results/projection/projection.json`, `fig_projection.pdf` |
| Measured judge tables (after real runs) | [M] | `scripts/run_all.sh` ➜ `jr analyze` | `results/analysis/*` |
| Every number in the PDF | all | the commands above | `results/**/numbers*.tex` (read by `report/report.tex`) |

### 4.4 Freeze

```bash
bash scripts/freeze.sh v1.0-final     # commit, tag, stamp tag + hash into the report, rebuild PDF
git push origin main --tags
```

---

## 5. Verification & ownership

### How we checked the work

| Check | What it shows | Run |
|---|---|---|
| 18 unit tests (`tests/test_units.py`) | loader, formats, cacheable prefix, parsers, agent normalisation, binary-search path and seeded coin flip, step-by-step stopping rule, cost formula including long-context pricing, Fleiss' κ = 0.210 on a published worked example, exact factor disagreement on a hand-computed case, runs-needed curve | `make test` |
| 5 evidence/projection tests (`tests/test_evidence.py`) | Wilson/Newcombe reference values; binary-search inversion round-trip through the real protocol code; step-by-step limits; the SE reading of DoVer triples λ; the projection model reproduces its calibrated accuracy and correctness-flip floor | `make test` |
| 2 end-to-end tests (`tests/test_pipeline.py`) | run ➜ checkpoint ➜ resume (nothing redone) ➜ added samples only ➜ every call logged ➜ every output written; MP-Bench join | `make test` |
| Estimator validation | bias ≤ 0.2 points and 95% coverage 91.7–95.0% on 300 synthetic datasets; κ identical to statsmodels on 200 random tables | `make validate` |
| Cross-checks against published numbers | our loader reproduces two published random baselines to 0.01 and finds the other two transposed; at the implied *q* our protocol code reproduces published binary-search accuracy (23.96 vs 23.98, 6.72 vs 6.90); scale matches the progress report's hand count exactly (2,342 calls per pass) | `make evidence` |
| Harness on real data | 3,312 verdicts and 14,192 calls over all 184 real logs, 0 errors | `make harness` |
| Determinism | evidence, validation and projection are seeded; rerunning reproduces `numbers*.tex` byte for byte | rerun and `git diff` |
| Spot check (real runs) | 5% of verdicts re-parsed and listed for manual review | `python scripts/spot_check.py` |

### Who owns what

The split follows the roles in our proposal and progress report (A, B, C).

| Member | Role | Owns |
|---|---|---|
| Sai Sri Harsha Chintalapati | A: setup and runner | `data.py`, `prompts.py`, `judges.py`, `protocols.py`, `runner.py`, `scale.py`, configs, `get_data.sh`, `harness_check.py`, `freeze.sh`, `run_all.sh` |
| Rishabh Gupta | B: design and statistics | `metrics.py`, `validate.py`, `evidence.py` (statistical reanalysis), `projection.py`, bootstrap and κ methodology |
| Srikara Thikireddy | C: analysis and writing | `analysis.py`, `mpbench.py`, noise-vs-ambiguity analysis, `spot_check.py`, report and checklist |

**AI assistance.** Code, tests and report drafts were written with help from an AI assistant (Claude), and we reviewed and tested the output. Every number in the report is computed by the scripts in this repository from the real benchmark files, published values (listed with sources in `evidence.py`), or seeded simulations. No number was typed in by hand.

---

## References

- S. Zhang et al. *Which Agent Causes Task Failures and When?* ICML 2025. arXiv:2505.00212. github.com/mingyin1/Agents_Failure_Attribution
- Y. In et al. *Rethinking Failure Attribution in Multi-Agent Systems (MP-Bench).* arXiv:2603.25001, 2026
- M. Ma et al. *DoVer: Intervention-Driven Auto Debugging for LLM Multi-Agent Systems.* ICLR 2026. arXiv:2512.06749
- A. Yagubyan. *The Coin Flip Judge? Reliability and Bias in LLM-as-a-Judge Evaluation.* arXiv:2606.13685, 2026
- J. L. Fleiss. *Measuring nominal scale agreement among many raters.* Psychological Bulletin 76(5), 1971
