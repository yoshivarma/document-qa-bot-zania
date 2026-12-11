.PHONY: install test run lint format eval

install:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements-dev.txt

test:
	PYTHONPATH=. .venv/bin/pytest -q

run:
	.venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

lint:
	.venv/bin/ruff check app tests evaluation

format:
	.venv/bin/ruff format app tests evaluation

# Live quality metrics against a running service (start it with `make run` first).
DOC ?= samples/document.json
GOLDEN ?= evaluation/golden.example.json
eval:
	PYTHONPATH=. .venv/bin/python -m evaluation.run_eval --doc $(DOC) --golden $(GOLDEN)
