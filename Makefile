PY ?= .venv/bin/python

.PHONY: install test lint mocks gateway study-a study-b study-c study-d smoke env

install:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -e ".[semantic,bench,dev]"

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests

# Two mock providers on :9001 (OpenAI format) and :9002 (Anthropic format).
mocks:
	$(PY) -m mockllm.server --port 9001 --name mock-a --profile configs/mock-realistic.yaml --workers 2 &
	$(PY) -m mockllm.server --port 9002 --name mock-b --profile configs/mock-realistic.yaml &

gateway:
	$(PY) -m gateway --config configs/gateway.yaml --port 8080

env:
	$(PY) -m bench.study env

study-a:
	$(PY) -m bench.study a --levels 100,250,500,750,1000 --tag main

study-b:
	$(PY) -m bench.study b --tag main

study-c:
	$(PY) -m bench.study c-prepare
	$(PY) -m bench.study c-qqp
	$(PY) -m bench.study c-run --replay full --tag main
	$(PY) -m bench.study c-run --replay full --semantic --threshold 0.98 --tag main
	$(PY) -m bench.study c-run --replay full --semantic --threshold 0.95 --tag main
	$(PY) -m bench.study c-run --replay sub10k --tag main
	$(PY) -m bench.study c-run --replay sub10k --semantic --threshold 0.98 --tag main
	$(PY) -m bench.study c-cost --tag main
	$(PY) -I scripts/c_hit_audit.py

study-d:
	$(PY) -m bench.study d --tag main

smoke:
	$(PY) -m bench.study smoke --n 10 --tag main
