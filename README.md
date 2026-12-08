# Proyecto Final - Marketing AI (Auditoría + Implementación)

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
- **Estado inicial**: script monolítico (`Limpieza de datos.py`) mezclando carga, limpieza, entrenamiento MLP y exportación; sin modularización, sin API/UI, sin pruebas, sin Makefile.
- **Riesgos detectados**: bajo desac acoplamiento, sin validación de entrada, sin reproducibilidad operativa, sin contrato de módulos, sin pruebas automatizadas.
- **Acción realizada**: refactor a arquitectura modular de 4 módulos + web + tests + auditoría automatizable.

## Requisitos
- Python 3.12+ (probado con 3.12)
- Dependencias en `requirements.txt`

## Instalación
```bash
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

## Ejecución
### Auditoría técnica
```bash
.venv/Scripts/python.exe scripts/audit.py
```

### Pruebas (120+)
```bash
.venv/Scripts/python.exe -m pytest -q
```

### Web interactiva
```bash
.venv/Scripts/python.exe -m src.web.app
```
Abrir: `http://localhost:5000`

## Makefile (Windows/Git Bash)
- `make install`
- `make audit`
- `make test`
- `make run`

## API (módulo web)
- `GET /api/health`
- `POST /api/load` (JSON `{path}` o multipart `file`)
- `POST /api/train` (entrena y guarda artefactos en `artifacts/model_bundle`)
- `POST /api/report` (métricas + recomendaciones)
- `POST /api/predict` (requiere entrenamiento previo; body `{records:[...]}`)

## Artefactos
- Modelo y preprocesador: `artifacts/model_bundle/`
- Reporte de auditoría: `reports/audit_report.json`
