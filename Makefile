PY ?= python
export PYTHONPATH := src

.PHONY: install fetch split baseline train export evaluate bench report all test quick-eval clean

install:
	$(PY) -m pip install -r requirements.txt

fetch:            ## needs Hugging Face access (or run the "Fetch data and base model" workflow)
	$(PY) -m distill.data fetch --n 50000
	$(PY) scripts/fetch_base_model.py

split:
	$(PY) -m distill.data split

baseline:
	$(PY) -m distill.baseline

train:
	$(PY) -m distill.train --epochs 2 --bf16

export:
	$(PY) -m distill.export

evaluate:
	$(PY) -m distill.evaluate

bench:
	$(PY) -m distill.bench

report:
	$(PY) -m distill.report

all: split baseline train export evaluate bench report

test:
	$(PY) -m pytest -q

quick-eval:       ## what CI runs: committed int8 model on 1,000 held-out documents
	$(PY) -m distill.quick_eval --min-f1 0.60

clean:
	rm -rf results/preds_*.npy models/minilm-edu models/onnx/model_fp32.onnx
