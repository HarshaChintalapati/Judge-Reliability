#!/usr/bin/env bash
# Freeze the submitted version: commit code + results, tag it, then build the report stamped with that tag and hash.
#   bash scripts/freeze.sh v1.0-final
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${1:-v1.0-final}"
if [[ -d data/whowhen ]]; then jr evidence > /dev/null; fi
jr analyze
git add -A results configs src tests scripts README.md RUBRIC_CHECKLIST.md requirements.txt pyproject.toml Makefile LICENSE .gitignore report/report.tex report/sections
for f in data/*.csv data/WHOWHEN_SOURCE.txt; do [[ -e "$f" ]] && git add "$f"; done
git commit -m "Freeze code and results for $TAG" || echo "nothing new to commit"
git tag -a "$TAG" -m "Final submitted version" -f
HASH="$(git rev-parse --short=12 "$TAG^{commit}")"
printf '\\newcommand{\\repotag}{%s}\n\\newcommand{\\repohash}{%s}\n' "$TAG" "$HASH" > report/version.tex
if command -v latexmk > /dev/null; then
  ( cd report && latexmk -pdf -g -quiet report.tex )
  git add report/version.tex report/report.pdf
  git commit -m "Report PDF for $TAG ($HASH)" || true
else
  git add report/version.tex && git commit -m "Version stamp for $TAG ($HASH)" || true
  echo "LaTeX not installed: report/report.pdf was not rebuilt. Upload report/ and results/ to Overleaf, or install TeX Live."
fi
echo "Tagged $TAG at $HASH. Push with: git push origin main --tags"
