# Proyecto Final - Marketing AI (Auditoría + Implementación)

[![Python](https://img.shields.io/badge/python-3.13%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/uv-Astral-DE5FE9?logo=astral&logoColor=white)](https://docs.astral.sh/uv/)
[![Ruff](https://img.shields.io/badge/ruff-lint%20%2B%20format-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)

Plataforma modular para analizar campañas de marketing digital, entrenar un modelo Transformer tabular para predicción de conversión y generar recomendaciones de contenido.

## Estructura (4 módulos)
1. **Módulo 1 - Cargue de datos**: `src/data/loader.py`
   - Carga CSV/ZIP/directorio, valida esquema y genera resumen de calidad.
2. **Módulo 2 - Limpieza y preparación**: `src/preprocessing/cleaner.py`
   - Limpieza, deduplicación, tipificación, split train/test y pipeline de preprocesamiento.
3. **Módulo 3 - Entrenamiento Transformer**: `src/model/transformer_model.py`
   - Transformer tabular (embeddings por feature + atención multi-cabeza) para clasificar conversión.
4. **Módulo 4 - Plataforma web interactiva**: `src/web/app.py` + `src/web/templates/index.html`
   - UI para carga de métricas, entrenamiento, informe e interpretación, recomendaciones de contenido.

## Auditoría (resumen)
- **Estado inicial**: script monolítico (`legacy_limpieza_de_datos.py`, antes `Limpieza de datos.py`) mezclando carga, limpieza, entrenamiento MLP y exportación; sin modularización, sin API/UI, sin pruebas, sin Makefile.
- **Riesgos detectados**: bajo desac acoplamiento, sin validación de entrada, sin reproducibilidad operativa, sin contrato de módulos, sin pruebas automatizadas.
- **Acción realizada**: refactor a arquitectura modular de 4 módulos + web + tests + auditoría automatizable.

## Requisitos
- Python 3.13+ (fijado en `.python-version`)
- [`uv`](https://docs.astral.sh/uv/) para gestionar entorno y dependencias (fuente: `pyproject.toml`/`uv.lock`)
- `requirements.txt` incluido (exportado desde uv) para compatibilidad

## Instalación
```bash
uv sync --dev
uv run pre-commit install   # opcional, recomendado
```

## Ejecución
### Auditoría técnica
```bash
make audit
# o: uv run python scripts/audit.py
```

### Pruebas (125)
```bash
make test
# verbose: make test-verbose
```

### Web interactiva (Streamlit)
```bash
uv run streamlit run streamlit_app.py
```
Abrir: [http://localhost:8501](http://localhost:8501)

> La configuración de Streamlit está en `.streamlit/config.toml` (localhost, sin telemetría).
> La lógica de la UI está separada en `src/web/streamlit_logic.py`.

### API web (Flask, alternativa)
```bash
make run
# o: uv run python -m src.web.app
```
Abrir: `http://localhost:5000`

## Calidad
```bash
make lint          # ruff check
make format        # ruff format
make check         # lint + formato + pruebas
```

## Makefile
- `make help` — lista comandos
- `make install` / `make dev`
- `make lint` / `make format` / `make check`
- `make test` / `make audit` / `make run` / `make clean`
- `uv run streamlit run streamlit_app.py` — web Streamlit (localhost:8501)

## API (módulo web)
- `GET /api/health`
- `POST /api/load` (JSON `{path}` o multipart `file`)
- `POST /api/train` (entrena y guarda artefactos en `artifacts/model_bundle`)
- `POST /api/report` (métricas + recomendaciones)
- `POST /api/predict` (requiere entrenamiento previo; body `{records:[...]}`)

## Artefactos
- Modelo y preprocesador: `artifacts/model_bundle/` (generado, no versionado)
- Reporte de auditoría: `reports/audit_report.json` (generado)

## Licencia

Este proyecto se distribuye bajo la licencia [MIT](./LICENSE).

## Crédito

Estandarización del proyecto realizada con la skill [`jan-project-standard`](.agents/skills/jan-project-standard/SKILL.md) (estructura, calidad y convenciones).
