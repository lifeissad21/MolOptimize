.PHONY: test clean mvp-demo

PYTHON ?= python3

test:
	$(PYTHON) -m pytest

clean:
	rm -rf .mvp_demo .pytest_cache
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +

mvp-demo:
	$(PYTHON) scripts/run_mvp_demo.py
