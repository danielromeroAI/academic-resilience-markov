# Thin wrapper around run_all.py (Windows users can call run_all.py directly).
PY ?= python

.PHONY: all quick test env clean check analysis figures tables numbers manifest paper

all:            ## full rebuild from the frozen snapshot to the PDF
	$(PY) run_all.py

quick:          ## fast smoke test with few bootstrap replicates (do not report)
	$(PY) run_all.py --quick

test:           ## definition and snapshot tests
	$(PY) -m pytest -q

env:            ## create the pinned environment in .venv
	$(PY) -m venv .venv && .venv/bin/pip install -r requirements.txt

check analysis figures tables numbers manifest paper:
	$(PY) run_all.py --stage $@

clean:          ## remove generated outputs (keeps the snapshot)
	rm -rf data/derived/*.csv outputs/results.json outputs/MANIFEST.sha256 outputs/tables/*.tex outputs/figures/*.p* outputs/numbers/*.tex
	cd manuscript && latexmk -C || true
