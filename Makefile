ifeq ($(OS),Windows_NT)
    DEFAULT_PYTHON := $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,python)
else
    DEFAULT_PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
endif

PYTHON ?= $(DEFAULT_PYTHON)
DOCKER_COMPOSE ?= docker compose

.PHONY: help install dev run test test-verbose lint format format-check check audit clean docker-build docker-up docker-down docker-logs docker-gradio docker-gradio-down

help: ## Muestra los comandos disponibles
	@echo "Comandos disponibles:"
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install: ## Instala dependencias de desarrollo
	$(PYTHON) -m pip install -r requirements-dev.txt

dev: install ## Prepara entorno de desarrollo (deps + pre-commit)
	$(PYTHON) -m pre_commit install

run: ## Ejecuta la plataforma web (Flask)
	$(PYTHON) -m src.web.app

test: ## Ejecuta pruebas (pytest)
	$(PYTHON) -m pytest -q

test-verbose: ## Ejecuta pruebas en modo verbose
	$(PYTHON) -m pytest -v

lint: ## Lint con Ruff
	$(PYTHON) -m ruff check .

format: ## Formatea con Ruff
	$(PYTHON) -m ruff format .

format-check: ## Verifica formato sin modificar
	$(PYTHON) -m ruff format --check .

check: lint format-check test ## Verificación completa (lint + formato + pruebas)

audit: ## Auditoría técnica del proyecto
	$(PYTHON) scripts/audit.py

clean: ## Limpia artefactos y cachés
	$(PYTHON) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('artifacts', '__pycache__', '.pytest_cache', '.ruff_cache')]"

docker-build: ## Construye la imagen Docker
	$(DOCKER_COMPOSE) build

docker-up: ## Levanta la web Flask en Docker
	$(DOCKER_COMPOSE) up -d

docker-down: ## Detiene y elimina los contenedores
	$(DOCKER_COMPOSE) down

docker-logs: ## Muestra logs del servicio web
	$(DOCKER_COMPOSE) logs -f web

docker-gradio: ## Levanta Gradio en Docker (profile gradio)
	$(DOCKER_COMPOSE) --profile gradio up -d gradio

docker-gradio-down: ## Detiene el servicio Gradio
	$(DOCKER_COMPOSE) --profile gradio down
