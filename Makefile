PYTHON ?= python

.PHONY: data synthetic features train train-fast evaluate smoke notebook readme serve test all clean

data:            ## Download the Olist dataset from Kaggle into data/raw
	$(PYTHON) scripts/download_data.py

synthetic:       ## Demo mode: synthetic Olist-schema data (NOT real results)
	$(PYTHON) scripts/make_synthetic_olist.py

features:        ## Clean orders, build leak-free features
	$(PYTHON) -m src.features

train: features  ## Tune and train all models (Optuna <= 40 trials/model)
	$(PYTHON) -m src.train

train-fast: features
	$(PYTHON) -m src.train --fast

evaluate:        ## Score the test split once, write reports/metrics.json + figures
	$(PYTHON) -m src.evaluate

notebook:        ## Execute the EDA / baseline-audit notebook
	$(PYTHON) scripts/build_eda_notebook.py

readme:          ## Render README tables and docs/CV_BULLET.md from metrics.json
	$(PYTHON) scripts/render_readme_table.py

serve:
	$(PYTHON) -m uvicorn app.main:app --host 0.0.0.0 --port 8000

test:
	$(PYTHON) -m pytest -q

smoke:          ## In-process call to /predict_eta, saves reports/api_example.json
	$(PYTHON) scripts/smoke_api.py

all: train evaluate smoke notebook readme test

clean:
	rm -rf data/processed/*.parquet models/*
