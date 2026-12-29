# One-command workflow. Activate the env first (conda activate bls-wage-story),
# or override the interpreter:  make data PY=~/miniconda3/envs/bls-wage-story/bin/python
PY ?= python

.PHONY: help env fetch data test notebooks figures model experiments report app all
help:        ## list targets
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'
env:         ## create the conda environment
	conda env create -f environment.yml
fetch:       ## download raw BLS data into data/raw (cached after the first run)
	$(PY) -m blsstory.fetch
data:        ## clean + engineer features + county vs worker tables -> data/processed
	$(PY) -m blsstory.pipeline
test:        ## run the test suite
	$(PY) -m pytest -q
notebooks:   ## re-execute every notebook in place
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
figures:     ## app charts (Plotly, PNG + PDF) and paper figures (matplotlib) -> reports/figures
	$(PY) -m blsstory.viz.export
	$(PY) -m blsstory.paperfig
model:       ## train + compare models (grouped CV), save the winner to models/
	$(PY) -m blsstory.modeling
experiments: ## bootstrap CIs, ablation, protocols, learning curve, calibration + robustness checks (~10 min)
	$(PY) -m blsstory.experiments
	$(PY) -m blsstory.robustness
report:      ## regenerate report tables/numbers, then compile the paper
	$(PY) -m blsstory.report
	cd reports/report && latexmk -pdf -interaction=nonstopmode report.tex
app:         ## run the Dash app locally
	$(PY) app/app.py
all: fetch data model experiments test figures report notebooks
