# CONSTITUTION — Proyecto Final - Marketing AI

> **Verdad central del proyecto.** Este documento define el propósito, el stack, la
> estructura, las convenciones y el flujo de trabajo de `Proyecto Final - Marketing AI`.
> Si algo aquí contradice al código, el código manda **y este archivo se actualiza**.

> ⚠️ **Directiva de mantenimiento:** cada vez que se realicen cambios significativos
> (nuevas funcionalidades, cambios arquitectónicos, adición de clases/módulos o ajustes
> de tecnologías), **se debe actualizar este archivo en el mismo commit** para mantener
> la verdad central del proyecto bien documentada.

---

## 0. Identidad del proyecto

| Campo | Valor |
|-------|-------|
| **Nombre** | Proyecto Final - Marketing AI |
| **Descripción** | Plataforma modular para analizar campañas de marketing digital, entrenar un modelo Transformer tabular para predicción de conversión y generar recomendaciones de contenido. |
| **Repositorio** | (local; remoto pendiente de configurar) |
| **Autoría** | ccserrano — ccserrano@users.noreply.github.com |
| **Licencia** | MIT |
| **Rama principal** | `main` |
| **Estado** | En desarrollo |

## 1. Propósito y no-propósito

### Propósito

Analizar métricas de campañas de marketing digital para predecir la probabilidad de conversión y generar recomendaciones accionables de contenido/canal, mediante un pipeline reproducible (carga → limpieza → entrenamiento → reporte/predicción).

### No-propósito

- No es un sistema de orquestación de campañas en producción ni un conector a plataformas publicitarias en tiempo real.
- No almacena datos personales sensibles fuera del dataset de trabajo local.
- No sustituye un proceso de MLOps completo (versionado de modelos/monitoreo en producción queda fuera del alcance actual).

## 2. Alcance

### Dentro del alcance

- Carga y validación de datasets CSV/ZIP/directorio con el esquema de marketing definido.
- Limpieza, deduplicación, tipificación y split train/test reproducible.
- Entrenamiento de un modelo Transformer tabular para clasificación de conversión.
- Exposición de API/GUI web (Flask) para cargar datos, entrenar, reportar y predecir.
- Pruebas automatizadas (pytest) y auditoría técnica del proyecto.

### Fuera del alcance (por ahora)

- Despliegue productivo (hosting, CI/CD remoto, autenticación de usuarios).
- Reentrenamiento automático programado y monitoreo de drift.
- Integración directa con fuentes externas (APIs de ads, CRM).

## 3. Stack técnico

| Categoría | Tecnología |
|-----------|------------|
| **Lenguaje** | Python 3.13+ |
| **Gestor de paquetes y entorno** | [`uv`](https://docs.astral.sh/uv/) (fuente de verdad) |
| **ML / datos** | pandas, NumPy, scikit-learn, TensorFlow/Keras |
| **Web / UI** | Streamlit (`streamlit_app.py`, UI principal) + Flask (API + HTML) y Gradio (`interfaz-web.py`, demo local) |
| **Testing** | [`pytest`](https://docs.pytest.org/) |
| **Linting / Formato** | [Ruff](https://docs.astral.sh/ruff/) |
| **Pre-commit** | [pre-commit](https://pre-commit.com) |
| **Automatización** | Makefile |

> ⚠️ **Regla dura:** toda gestión de dependencias y entornos pasa por `uv` (`pyproject.toml` + `uv.lock`).
> `requirements.txt` se mantiene **exportado desde uv** para compatibilidad, pero no es la fuente de verdad.

## 4. Estructura del repositorio

```text
Proyecto-final/
├── src/
│   ├── data/            # carga y validación de datos (loader)
│   ├── preprocessing/   # limpieza y pipeline de features
│   ├── model/           # Transformer tabular (entrenamiento/eval)
│   └── web/             # app Flask + templates/static + lógica Streamlit
├── tests/               # pruebas (pytest)
├── scripts/             # utilidades (audit.py)
├── docs/                # documentación
├── artifacts/           # artefactos de modelo (generado, no versionado)
├── reports/             # reportes generados (no versionado)
├── .streamlit/          # config Streamlit (localhost, sin telemetría)
├── streamlit_app.py     # entrypoint web Streamlit (UI)
├── interfaz-web.py      # demo Gradio (artefactos preentrenados)
├── legacy_limpieza_de_datos.py  # script monolítico original (referencia)
├── CONSTITUTION.md      # este archivo — verdad central
├── README.md            # puerta de entrada pública
├── CONTRIBUTING.md      # guía de contribución
├── CODE_OF_CONDUCT.md   # código de conducta
├── Makefile             # automatización de tareas
├── pyproject.toml       # metadatos y dependencias (uv)
├── uv.lock              # lockfile determinista (versionado)
├── .python-version      # versión de Python fijada
└── .pre-commit-config.yaml  # hooks de calidad
```

## 5. Convenciones de código

- **Estilo:** [PEP 8](https://peps.python.org/pep-0008/) y [PEP 257](https://peps.python.org/pep-0257/),
  impuesto por **Ruff** (`line-length = 100`, comillas dobles).
- **Tipado:** anotaciones en funciones y firmas públicas.
- **Nomenclatura:** `snake_case` (funciones/variables), `PascalCase` (clases),
  `UPPER_CASE` (constantes).
- **Docstrings:** en módulos, clases y funciones públicas.
- **Pruebas:** `pytest` con el patrón **AAA** (*Arrange · Act · Assert*).
- **Idioma:** UI, comentarios y commits en español; identificadores de código en inglés.
- **Reglas propias:**
  - El esquema de datos canónico está definido en `src/data/loader.py` (`REQUIRED_COLUMNS`).
  - La lógica de preprocesamiento/modelo vive en `src/`, no en scripts sueltos ni en la UI.
  - La UI web en Streamlit (`streamlit_app.py`) mantiene la lógica separada en `src/web/streamlit_logic.py` (sin `st.*` en la lógica).
  - Configuración de Streamlit versionada en `.streamlit/config.toml` (localhost, sin telemetría).
  - Los artefactos generados (`artifacts/`, `reports/`) no se versionan.

## 6. Calidad y automatización

| Herramienta | Rol | Comando |
|-------------|-----|---------|
| `uv` | Entornos y dependencias | `uv sync` |
| Ruff | Lint + formato | `make lint` / `make format` |
| `pytest` | Pruebas | `make test` |
| `pre-commit` | Hooks antes de cada commit | `uv run pre-commit install` |
| Makefile | Interfaz de tareas | `make help` / `make check` |

- Ningún commit se salta los hooks (`--no-verify` está prohibido salvo causa justificada y documentada).
- La verificación local antes de integrar es `make check`.
- Toda dependencia nueva entra con `uv add` / `uv add --dev` (nunca editando `uv.lock` a mano).

## 7. Repositorio y Git

- **Remoto:** pendiente de configurar (recomendado SSH: `git@github.com:<usuario>/proyecto-final-marketing-ai.git`).
- **Rama principal:** `main`
- **Estrategia de ramas:** `feat/...`, `fix/...`, `docs/...`, `refactor/...`, `test/...`, `chore/...`; integración vía Pull Request.
- **Commits:** [Conventional Commits](https://www.conventionalcommits.org/) —
  `feat:`, `fix:`, `docs:`, `refactor:`, `style:`, `test:`, `chore:`.

## 8. Flujo diario (commit + push)

```bash
# 1. Ver cambios
git status

# 2. Verificación completa (lint + formato + pruebas)
make check

# 3. Agregar y commitear (los hooks se ejecutan solos)
git add -A
git commit -m "tipo: mensaje descriptivo"

# 4. Subir a GitHub
git push
```

## 9. Historial de decisiones técnicas

| Fecha | Decisión | Motivo |
|-------|----------|--------|
| 2026-12-08 | Refactor de script monolítico a arquitectura modular (4 módulos + web + tests) | Desacoplar responsabilidades, permitir pruebas y operación reproducible |
| 2026-12-08 | Adoptar `uv` + `pyproject.toml` (eliminar `requirements.txt`) | Reproducibilidad; gestor único de entornos/deps (regla del estándar) |
| 2026-12-08 | Adoptar Ruff (lint + formato) y pre-commit | Calidad automatizada antes de cada commit |
| 2026-12-08 | Fijar Python 3.13 en `.python-version` | Alinear entorno con la versión disponible y el estándar |
| 2026-12-08 | Adoptar licencia MIT y `CONSTITUTION.md` como fuente única de verdad | Claridad legal y operativa |
| 2026-12-08 | Ejecutar la funcionalidad web con Streamlit (`streamlit_app.py`) y lógica separada en `src/web/streamlit_logic.py`; conservar `.streamlit/config.toml` (localhost, sin telemetría) | UI interactiva simple y mantenible; separación UI/lógica testeable |
| 2026-12-08 | Usar la skill `developing-with-streamlit` como complemento de `jan-project-standard` para la UI web | Lineamientos consistentes de Streamlit (lógica separada, config local sin telemetría) |

## 10. Notas y tareas pendientes

- [ ] Configurar remoto en GitHub y proteger `main`.
- [ ] Aumentar cobertura de pruebas sobre `interfaz-web.py` y flujos de entrenamiento reales.
- [ ] Evaluar extracción de la demo Gradio a módulo/entrada formal o documentar su uso.
- [ ] Revisar dependencias pesadas (TensorFlow) y tiempos de instalación en CI.

## 11. Configuración local (no trackear)

> Configuración específica de la máquina local. **NO incluir en commits.**

Si se desea identidad Git automática por carpeta, usar `includeIf` en `~/.gitconfig`
(ver skill `jan-project-standard` → `references/git-identity.md`). No se aplica por defecto.
