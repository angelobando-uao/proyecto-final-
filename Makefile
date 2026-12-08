.PHONY: help install dev run lint format check test audit clean

# Usa uv para garantizar el entorno (macOS/Linux). Sin pip/requirements.txt.
UV := uv
PYTHON := $(UV) run python

help: ## Muestra los comandos disponibles
	@echo "Comandos disponibles:"
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Sincroniza dependencias (incluye dev)
	$(UV) sync --dev

dev: install ## Prepara entorno de desarrollo (deps + pre-commit)
	$(UV) run pre-commit install

run: ## Ejecuta la plataforma web (Flask)
	$(PYTHON) -m src.web.app

lint: ## Lint con Ruff
	$(UV) run ruff check .

format: ## Formatea con Ruff
	$(UV) run ruff format .

format-check: ## Verifica formato sin modificar
	$(UV) run ruff format --check .

test: ## Ejecuta pruebas (pytest)
	$(UV) run pytest -q

test-verbose: ## Ejecuta pruebas en modo verbose
	$(UV) run pytest -v

check: lint format-check test ## Verificación completa (lint + formato + pruebas)

audit: ## Auditoría técnica del proyecto
	$(PYTHON) scripts/audit.py

clean: ## Limpia artefactos y cachés
	rm -rf artifacts __pycache__ .pytest_cache .ruff_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
