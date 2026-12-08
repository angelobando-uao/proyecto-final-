.PHONY: install run test audit clean train-web-help

PYTHON=.venv/Scripts/python.exe
PIP=.venv/Scripts/python.exe -m pip
PYTEST=.venv/Scripts/python.exe -m pytest

install:
	$(PIP) install -r requirements.txt

run:
	$(PYTHON) -m src.web.app

test:
	$(PYTEST) -q

test-verbose:
	$(PYTEST) -v

audit:
	$(PYTHON) scripts/audit.py

clean:
	rm -rf artifacts __pycache__ .pytest_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
