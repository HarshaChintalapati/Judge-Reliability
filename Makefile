# Common tasks. Real runs need OPENAI_API_KEY and/or ANTHROPIC_API_KEY in the environment.
.PHONY: install data test smoke validate evidence project harness nokey estimate tier1 tier2 tier3 analyze report freeze

install:
	pip install -r requirements.txt && pip install -e .

data:
	bash scripts/get_data.sh

test:
	pytest -q

smoke:            ## full pipeline on synthetic judges and fixture logs (no keys, no cost)
	rm -rf results/smoke
	jr run configs/smoke_mock.yaml
	jr analyze --raw results/smoke/raw --data tests/fixtures/whowhen_mini --overlap none --out results/smoke/analysis --bootstrap 200

validate:         ## [S] estimator validation on synthetic data (about 6 minutes on 2 cores)
	jr validate

evidence:         ## [M][P] dataset statistics, scale/cost, published reanalysis (needs data/whowhen)
	jr evidence

project:          ## [J] calibrated projection + sensitivity (about 8 minutes)
	jr project

harness:          ## [M] runner over all 184 real logs with synthetic judges
	python scripts/harness_check.py

nokey: test data evidence validate project harness report   ## everything in the submitted report, no API keys

estimate:         ## calls, tokens and cost of each tier, before spending anything
	for c in tier1_haiku tier1_curve tier2_judges tier3a_gpt4o_bs tier3b_gpt4o_sbs; do jr estimate configs/$$c.yaml; done

tier1:
	jr run configs/tier1_haiku.yaml && jr run configs/tier1_curve.yaml
tier2:
	jr run configs/tier2_judges.yaml
tier3:
	jr run configs/tier3a_gpt4o_bs.yaml && jr run configs/tier3b_gpt4o_sbs.yaml

analyze:
	jr analyze

report:
	cd report && latexmk -pdf -quiet report.tex

freeze:
	bash scripts/freeze.sh v1.0-final
