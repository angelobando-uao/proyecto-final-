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
   - Interfaz Gradio alternativa (`interfaz-web.py`): simulador que muestra la probabilidad de conversión final con semáforo y recomendación.

## Auditoría (resumen)
- **Estado inicial**: script monolítico (`legacy_limpieza_de_datos.py`, antes `Limpieza de datos.py`) mezclando carga, limpieza, entrenamiento MLP y exportación; sin modularización, sin API/UI, sin pruebas, sin Makefile.
- **Riesgos detectados**: bajo desac acoplamiento, sin validación de entrada, sin reproducibilidad operativa, sin contrato de módulos, sin pruebas automatizadas.
- **Acción realizada**: refactor a arquitectura modular de 4 módulos + web + tests + auditoría automatizable.

## Requisitos
- Python 3.13+ (fijado en `.python-version`)
- [`uv`](https://docs.astral.sh/uv/) para gestionar entorno y dependencias (fuente: `pyproject.toml`/`uv.lock`)
- `requirements.txt` incluido (exportado desde uv) para compatibilidad

## Configuración de acceso (.env)
Las credenciales **no** están en el código. Se leen del archivo `.env` (excluido de Git):

```bash
cp .env.example .env
# Edita .env y define APP_USER, APP_PASSWORD y APP_SECRET_KEY
```

Variables usadas:
- `APP_USER` / `APP_PASSWORD`: usuario y contraseña de la pantalla de login.
- `APP_SECRET_KEY`: clave de sesión de la web Flask (usa un valor largo y aleatorio).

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

### Interfaz Gradio (simulador de campañas)
Carga el modelo entrenado de `marketing_ai_bundle/` y muestra la probabilidad de conversión final.
```bash
.venv/Scripts/python.exe interfaz-web.py
```
- Pide **usuario y contraseña** antes de mostrar la app (credenciales de `APP_USER`/`APP_PASSWORD` en `.env`).
- Se sirve en local y Gradio elige un puerto libre automáticamente.
- Para generar un enlace público: `GRADIO_SHARE=1` (requiere internet).
- Para fijar host/puerto: `GRADIO_SERVER_NAME` y `GRADIO_SERVER_PORT`.

#### Diagnóstico de sitio web o canal social
La misma interfaz incluye una sección para pegar la **URL de una página o perfil social**.
El sistema descarga el contenido y calcula señales reales de marketing digital
(SEO, mobile y rendimiento, conversión, analítica/tracking, presencia social) para
generar un **puntaje 0–100 y recomendaciones priorizadas**.

- El resultado se presenta en orden: **resumen del diagnóstico** (puntaje, señales y
  categorías) y luego las **recomendaciones priorizadas** (Alta, Media, Baja).
- Es una auditoría heurística **independiente** del modelo de conversión tabular.
- Funciona con páginas HTML públicas; redes sociales (Instagram, TikTok, etc.) suelen
  exponer poco contenido sin JavaScript/login, por lo que sus métricas profundas
  requieren su API oficial. El sistema lo advierte en el resultado.
- Por seguridad se rechazan esquemas no http(s) y direcciones locales/privadas.

## Calidad
```bash
make lint          # ruff check
make format        # ruff format
make check         # lint + formato + pruebas
```

## Makefile (Windows, Linux y macOS)
- `make help` — lista comandos
- `make install` / `make dev`
- `make lint` / `make format` / `make check`
- `make test` / `make audit` / `make run` / `make clean`
- `make docker-build` / `make docker-up` / `make docker-down` / `make docker-logs`
- `uv run streamlit run streamlit_app.py` — web Streamlit (localhost:8501)

## Docker
Empaqueta ambas interfaces en la misma imagen: la web Flask (`src.web.app`) y la Gradio (`interfaz-web.py`).

```bash
# 1. Configura credenciales (opcional; si faltan, el login devuelve 503)
cp .env.example .env

# 2. Web Flask en http://localhost:5000
docker compose up -d --build
```

Interfaz Gradio (servicio opcional con profile `gradio`) en `http://localhost:7860`:
```bash
docker compose --profile gradio up -d gradio
```

Comandos útiles:
```bash
docker compose logs -f web        # logs Flask
docker compose --profile gradio logs -f gradio   # logs Gradio
docker compose down               # detener y eliminar
```

Notas:
- `.env` se inyecta como variables de entorno (no se copia dentro de la imagen).
- `./artifacts` (modelo web), `./reports` y `./reportes_pdf` (PDF de Gradio) se montan como volúmenes para persistir datos.
- La imagen incluye TensorFlow, por lo que el build puede tardar y ocupar varios cientos de MB.
- La interfaz Gradio usa `marketing_ai_bundle/` incluido en la imagen; el enlace público (`share`) queda desactivado por defecto (`GRADIO_SHARE=0`).

## API (módulo web)
- `GET /api/health`
- `POST /api/load` (JSON `{path}` o multipart `file`)
- `POST /api/train` (entrena y guarda artefactos en `artifacts/model_bundle`)
- `POST /api/report` (métricas + recomendaciones)
- `POST /api/predict` (requiere entrenamiento previo; body `{records:[...]}`)

## Artefactos
- Modelo Gradio y preprocesador: `marketing_ai_bundle/` (`marketing_dl_model.keras`, `preprocessor.joblib`)
- Modelo y preprocesador del módulo web: `artifacts/model_bundle/` (se genera al entrenar)
- Reporte de auditoría: `reports/audit_report.json`

> **Modelos pesados**: `*.h5` se gestiona con Git LFS (ver `.gitattributes`). Los artefactos
> regenerables (`model.h5`, `artifacts/`, `.gradio/`) están excluidos vía `.gitignore`.

## Licencia

Este proyecto se distribuye bajo la licencia [MIT](./LICENSE).

## Crédito

Estandarización del proyecto realizada con la skill [`jan-project-standard`](.agents/skills/jan-project-standard/SKILL.md) (estructura, calidad y convenciones).
