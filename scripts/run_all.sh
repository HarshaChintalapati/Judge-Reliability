#!/usr/bin/env bash
# Everything in one command: install, download Who&When, run the judges, analyse, spot-check,
# freeze (tag v1.0-final) and rebuild the report with the measured results filled in.
#
#   export ANTHROPIC_API_KEY=...            # tier 1 (Claude Haiku 5.5), about $7-13, 1-2 hours unattended
#   bash scripts/run_all.sh
#
#   export OPENAI_API_KEY=...               # also tiers 2-3 (GPT-4o, Sonnet 5.5), about $100 more
#   TIERS="1 2 3" bash scripts/run_all.sh
#
# Optional: MPBENCH_DIR=path/to/MP-Bench (after its preprocessing) for the noise-vs-ambiguity table,
# or put an existing data/mpbench_overlap.csv in place. Safe to rerun: finished work is never redone.
set -euo pipefail
cd "$(dirname "$0")/.."
pip install -q -r requirements.txt && pip install -q -e .
[[ -d data/whowhen ]] || bash scripts/get_data.sh
if [[ -n "${MPBENCH_DIR:-}" ]]; then jr mpbench --mpbench "$MPBENCH_DIR"; fi
for t in ${TIERS:-1}; do
  case "$t" in
    1) jr run configs/tier1_haiku.yaml && jr run configs/tier1_curve.yaml ;;
    2) jr run configs/tier2_judges.yaml ;;
    3) jr run configs/tier3a_gpt4o_bs.yaml && jr run configs/tier3b_gpt4o_sbs.yaml ;;
    *) echo "unknown tier $t" ;;
  esac
done
jr analyze
python scripts/spot_check.py || echo "Spot check: see results/analysis/spot_check.csv"
bash scripts/freeze.sh v1.0-final
