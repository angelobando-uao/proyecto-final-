.PHONY: install run test audit clean train-web-help docker-build docker-up docker-down docker-logs docker-gradio docker-gradio-down

PYTHON=.venv/Scripts/python.exe
PIP=.venv/Scripts/python.exe -m pip
PYTEST=.venv/Scripts/python.exe -m pytest
DOCKER_COMPOSE=docker compose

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

docker-build:
	$(DOCKER_COMPOSE) build

docker-up:
	$(DOCKER_COMPOSE) up -d

docker-down:
	$(DOCKER_COMPOSE) down

docker-logs:
	$(DOCKER_COMPOSE) logs -f web

docker-gradio:
	$(DOCKER_COMPOSE) --profile gradio up -d gradio

docker-gradio-down:
	$(DOCKER_COMPOSE) --profile gradio down
