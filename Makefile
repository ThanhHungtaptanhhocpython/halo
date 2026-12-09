.PHONY: install mock-pipeline test

install:
	python3 -m venv .venv
	. .venv/bin/activate && pip install -e ".[dev]"

mock-pipeline:
	. .venv/bin/activate && bash scripts/run_pipeline.sh --backend mock --train 64 --eval 16 --smoke 8

test:
	. .venv/bin/activate && pytest -q
