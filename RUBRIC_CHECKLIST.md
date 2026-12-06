# Grading-rubric compliance checklist

Audited against the instructor's final-report instructions on 2026-12-06. Page numbers refer to `report/report.pdf` at tag `v1.0-final`.

## Submission items

| Requirement | Where | Status |
|---|---|---|
| Final PDF report | `report/report.pdf` (9 pages) | Done |
| Accessible GitHub repository (public, or private with instructor access) | https://github.com/HarshaChintalapati/Judge-Reliability | **Action for the group:** push with `git push -u origin main --tags`, then make the repo public or add the instructor |
| README with installation and run instructions | `README.md` §3–4; install tested in a clean virtualenv | Done |
| Page limit: at most 10 pages including title, figures, tables, references | 9 pages | Done |
| Source files on GitHub, not pasted into the report | report cites files and functions; one 6-line excerpt and one abridged record (walkthrough) | Done |
| Claims supported by code, data, experiments or citations | every number in the PDF is read from `results/**/numbers*.tex` written by scripts; published numbers are cited and listed with sources in `evidence.py` | Done |
| Unfinished work labelled explicitly | Abstract; §1 "What is not finished"; §6 measurement procedure; §7 evidence tags [M]/[P]/[S]/[J]; §8 (i); `STATUS.md` | Done |
| Negative results labelled explicitly | §7.2 slight under-coverage (91.7%); §7.5 underpowered ambiguity test (≥17-point gap needed); majority voting does not help step accuracy; §7.1 published baseline error; §8 (iii) | Done |

## Report contents

| Rubric section (suggested length) | Report location | Notes |
|---|---|---|
| Title and abstract (0.5 p) | p. 1 | States results with evidence tags; says no judge API calls were made |
| Introduction and contributions (1 p): problem, why it matters, gap, 2–3 contributions, what is finished | §1, pp. 1–2 | Three contributions, each marked finished; explicit "What is not finished" |
| Background and related work (0.5 p) | §2, p. 2 | Who&When, MAST, TRAIL, AgenTracer, DoVer, MT-Bench, Coin Flip Judge, MP-Bench |
| Problem formulation and objectives (1 p) | §3, p. 2 | Formal definitions (accuracy, D_X, excess Δ_X with proof sketch, SA, κ, R(k), λ); objectives O0–O4 mapped to deliverables D1–D4 |
| System architecture and methodology (1.5 p) | §4, p. 3 | Fig. 1 architecture; protocols, formats, factorial design; statistics (task bootstrap, Wilson/Newcombe, Fréchet bounds, χ² interval for λ); projection model; validation design |
| Implementation and GitHub walkthrough (2 p) | §5, pp. 3–4 | Module table with key functions; execution path of one verdict; saved-record schema; engineering decisions (cost, robustness, reproducibility); core code excerpt; 25 tests |
| Experimental setup (1 p): datasets, workloads, hardware, software versions, baselines, metrics, parameters, seeds, measurement procedure, how to reproduce each figure/table | §6, pp. 4–5 | Dataset commit + SHA-256; judges + prices; Python/package versions; 2-core CPU; baselines; all parameters and seeds; Table 1 maps every result to a command |
| Results and implications (1.5 p), few figures | §7, pp. 5–8 | Two result figures (Fig. 2, Fig. 3) plus three tables (2–4). Covers judge reliability, protocol sensitivity, cross-model disagreement, majority voting and annotation ambiguity, plus a 7-item checklist (D4) |
| Limitations and conclusion (0.5 p) | §8, p. 8 | Six limitations including unfinished runs and model assumptions |
| Key references (0.5 p) | pp. 8–9 | 9 references with venues and arXiv IDs |

## README mandatory items

| Item | README section | Contents |
|---|---|---|
| Repository & frozen version | §1 | GitHub release/tag `v1.0-final` (named on the title page, hash on the release page), code/prompt versions, dataset commit `b2bae5c` + SHA-256, model IDs, committed outputs |
| Architecture & execution path | §2 | data-flow diagram, 7-step path of one verdict, module map |
| Environment & dependencies | §3 | Python 3.13.18, pinned `requirements.txt`, LaTeX, network notes, API keys (optional), sampling settings, prices |
| Reproduction procedure | §4 | `make nokey` (no keys, about 15 min); optional real runs; table mapping each report item to command and output; freeze |
| Verification & ownership | §5 | 25 tests, validation, cross-checks against published numbers, harness on real data, determinism, spot check; member ownership; AI-assistance disclosure |

## Evidence types used in the report

| Tag | Results |
|---|---|
| [M] measured by us | dataset statistics; corrected random baseline (two transposed published cells); scale 70,260 calls / 354M tokens (progress report: 70,260 / 349M); cost $591 list / $359 cached; harness 3,312 verdicts, 0 errors; binary-search inversion check with protocol code |
| [P] published, re-analysed | Who&When Tables 1 & 4 with Wilson CIs; 4/12 differences distinguishable; Fréchet bounds (≥19.1 points across protocols, ≥12.9 across judges); DoVer three-run spreads → λ = 0.57 [0.34, 1.09]; step-index effect +25.2 [16.6, 33.8] points |
| [S] synthetic validation | bias ≤ 0.2 points; coverage 91.7–95.0%; κ matches statsmodels |
| [J] projected (not measured) | D_sample agent 40.5% [25.8, 56.0]; one verdict = majority on 72.5%; k90 ≈ 8; majority gain +5.0 (agent), +1.0 (step); cross-cell disagreement 48.5% at ρ = 0.95; 80% power needs a 17-point gap |

## Remaining risks and mitigations

| Risk of deduction | Mitigation in this submission | Residual action |
|---|---|---|
| No measured results from real judges (D1–D3) | Maximum evidence extracted (real data, published reanalysis, calibrated projection with intervals and sensitivity); every number tagged; one-command real run | Optional: `export ANTHROPIC_API_KEY=...; bash scripts/run_all.sh` (about $10, 1–2 h) replaces the projections with measurements |
| Projections mistaken for measurements | [J] tags in table/figure captions and text; "Not measurements" in the Table 4 caption; README status section | None |
| Repository not accessible to the grader | Instructions in README §1 | Push, and make the repo public or add the instructor |
| Ownership attribution | README §5 follows proposal roles A/B/C | Group to confirm the mapping |
| Discrepancy with the final presentation (simulated numbers) | Stated in §1, §8 and README | None |
