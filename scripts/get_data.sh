#!/usr/bin/env bash
# Download Who&When (Zhang et al., ICML 2025) into data/whowhen and record exactly which files were
# used in data/WHOWHEN_SOURCE.txt (committed with the results).
#   bash scripts/get_data.sh                          # git clone of the authors' repo (latest commit)
#   WHOWHEN_COMMIT=<sha> bash scripts/get_data.sh     # a specific commit
# If git clone is not possible (e.g. a restricted network), the script downloads the 184 task files
# one by one from raw.githubusercontent.com (branch main) instead. Either way the SHA-256 over all
# files is recorded, so two downloads can be compared exactly.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO_URL="${WHOWHEN_REPO:-https://github.com/mingyin1/Agents_Failure_Attribution.git}"
RAW="https://raw.githubusercontent.com/mingyin1/Agents_Failure_Attribution/${WHOWHEN_COMMIT:-main}/Who%26When"
TMP="$(mktemp -d)"
rm -rf data/whowhen && mkdir -p data/whowhen
if git clone --quiet "$REPO_URL" "$TMP/src" 2>/dev/null; then
  if [[ -n "${WHOWHEN_COMMIT:-}" ]]; then git -C "$TMP/src" checkout --quiet "$WHOWHEN_COMMIT"; fi
  METHOD="git clone $REPO_URL"
  COMMIT="$(git -C "$TMP/src" rev-parse HEAD)"
  cp -r "$TMP/src/Who&When/Algorithm-Generated" "$TMP/src/Who&When/Hand-Crafted" data/whowhen/
else
  METHOD="per-file download from $RAW"
  COMMIT="${WHOWHEN_COMMIT:-branch main (commit not resolvable without git; see dataset_sha256)}"
  for sub in Algorithm-Generated Hand-Crafted; do
    mkdir -p "data/whowhen/$sub"; miss=0
    for i in $(seq 1 400); do
      f="data/whowhen/$sub/$i.json"
      if curl -fsS --max-time 60 -o "$f" "$RAW/$sub/$i.json" 2>/dev/null; then miss=0; else rm -f "$f"; miss=$((miss+1)); [[ $miss -ge 15 ]] && break; fi
    done
  done
fi
rm -rf "$TMP"
SHA="$(python -c 'from judge_reliability.data import dataset_fingerprint as f; print(f("data/whowhen"))')"
N_AG="$(ls data/whowhen/Algorithm-Generated/*.json | wc -l)"
N_HC="$(ls data/whowhen/Hand-Crafted/*.json | wc -l)"
cat > data/WHOWHEN_SOURCE.txt <<META
method: $METHOD
commit: $COMMIT
downloaded_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)
algorithm_generated_files: $N_AG
hand_crafted_files: $N_HC
dataset_sha256: $SHA
META
cat data/WHOWHEN_SOURCE.txt
[[ "$N_AG" == 126 && "$N_HC" == 58 ]] || echo "WARNING: expected 126 + 58 files"
