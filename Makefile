PY ?= python
MANIFEST ?= data/manifest.csv

.PHONY: test smoke serve audit report docker
test:
	$(PY) -m pytest -q

# end-to-end pipeline check on the synthetic stand-in corpus (NOT a research result)
smoke:
	$(PY) -m src.data.synthetic --root data/synthetic --n-sources 60 --out data/synthetic_manifest.csv
	$(PY) -m src.training.train --config configs/experiments/smoke_synthetic.yaml \
	    --manifest data/synthetic_manifest.csv --out experiments/smoke

audit:
	$(PY) -m src.data.audit --manifest $(MANIFEST) --out reports/audit --hash

serve:
	AUDIOGUARD_CKPT=$${AUDIOGUARD_CKPT:-experiments/smoke/best.pt} $(PY) -m uvicorn backend.app:app --port 8000

# collect every experiments/**/results.json (+ ablation tables) into one Markdown summary
report:
	$(PY) -m src.evaluation.report --root experiments --out reports/results_summary.md

docker:
	docker build -t audioguard .
