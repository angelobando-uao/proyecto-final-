"""Lógica pura para la interfaz web Streamlit (sin dependencias de st.*)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
BUNDLE_DIR = BASE_DIR / "marketing_ai_bundle"

DEFAULT_INPUT: dict[str, Any] = {
    "Age": 35,
    "Gender": "Female",
    "Income": 65000,
    "CampaignChannel": "Social Media",
    "CampaignType": "Conversion",
    "AdSpend": 2500.0,
    "ClickThroughRate": 0.12,
    "ConversionRate": 0.08,
    "WebsiteVisits": 15,
    "PagesPerVisit": 4.5,
    "TimeOnSite": 6.0,
    "SocialShares": 20,
    "EmailOpens": 5,
    "EmailClicks": 2,
    "PreviousPurchases": 2,
    "LoyaltyPoints": 1500,
}

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "Age": (18, 100),
    "Income": (0, 10_000_000),
    "AdSpend": (0, 1_000_000),
    "ClickThroughRate": (0.0, 1.0),
    "ConversionRate": (0.0, 1.0),
    "WebsiteVisits": (0, 10_000),
    "PagesPerVisit": (0.0, 100.0),
    "TimeOnSite": (0.0, 10_000.0),
    "SocialShares": (0, 1_000_000),
    "EmailOpens": (0, 1_000_000),
    "EmailClicks": (0, 1_000_000),
    "PreviousPurchases": (0, 10_000),
    "LoyaltyPoints": (0, 10_000_000),
}


def resolve_model_path(bundle_dir: Path | None = None) -> Path:
    """Devuelve la ruta del modelo, priorizando .h5 y luego .keras."""
    bundle = Path(bundle_dir) if bundle_dir else BUNDLE_DIR
    h5_path = bundle / "marketing_dl_model.h5"
    keras_path = bundle / "marketing_dl_model.keras"
    if h5_path.exists():
        return h5_path
    if keras_path.exists():
        return keras_path
    raise FileNotFoundError(f"No se encontró modelo .h5/.keras en {bundle}")


def resolve_preprocessor_path(bundle_dir: Path | None = None) -> Path:
    """Devuelve la ruta del preprocesador joblib."""
    bundle = Path(bundle_dir) if bundle_dir else BUNDLE_DIR
    path = bundle / "preprocessor.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No se encontró preprocesador en {path}")
    return path


def load_preprocessor(bundle_dir: Path | None = None):
    """Carga el preprocesador entrenado."""
    return joblib.load(resolve_preprocessor_path(bundle_dir))


def load_model(bundle_dir: Path | None = None):
    """Carga el modelo Keras (h5/keras) desde el bundle."""
    import tensorflow as tf

    return tf.keras.models.load_model(resolve_model_path(bundle_dir))


def expected_columns(preprocessor) -> list[str]:
    """Obtiene las columnas esperadas por el preprocesador."""
    cols = getattr(preprocessor, "feature_names_in_", None)
    if cols is None:
        return list(DEFAULT_INPUT.keys())
    return list(cols)


def _coerce_numeric(name: str, value: Any) -> float | int:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        raise ValueError(f"El campo '{name}' es obligatorio.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"El campo '{name}' debe ser numérico.") from exc
    if not np.isfinite(number):
        raise ValueError(f"El campo '{name}' debe ser un número finito.")
    lo, hi = NUMERIC_BOUNDS.get(name, (-np.inf, np.inf))
    if number < lo or number > hi:
        raise ValueError(f"El campo '{name}' debe estar entre {lo} y {hi}.")
    if name in {
        "Age",
        "WebsiteVisits",
        "SocialShares",
        "EmailOpens",
        "EmailClicks",
        "PreviousPurchases",
        "LoyaltyPoints",
        "Income",
    }:
        return int(round(number))
    return float(number)


def validate_input(payload: dict[str, Any]) -> dict[str, Any]:
    """Valida y normaliza la entrada del usuario."""
    data = {**DEFAULT_INPUT, **(payload or {})}
    clean: dict[str, Any] = {}

    gender = str(data.get("Gender", "")).strip()
    if gender not in {"Male", "Female"}:
        raise ValueError("Gender debe ser 'Male' o 'Female'.")
    clean["Gender"] = gender

    channel = str(data.get("CampaignChannel", "")).strip()
    allowed_channels = {"Social Media", "Email", "PPC", "SEO", "Referral"}
    if channel not in allowed_channels:
        raise ValueError(f"CampaignChannel debe ser uno de: {sorted(allowed_channels)}.")
    clean["CampaignChannel"] = channel

    campaign_type = str(data.get("CampaignType", "")).strip()
    allowed_types = {"Conversion", "Awareness", "Consideration", "Retention"}
    if campaign_type not in allowed_types:
        raise ValueError(f"CampaignType debe ser uno de: {sorted(allowed_types)}.")
    clean["CampaignType"] = campaign_type

    for key in DEFAULT_INPUT:
        if key in {"Gender", "CampaignChannel", "CampaignType"}:
            continue
        clean[key] = _coerce_numeric(key, data.get(key))

    # Regla de consistencia: clics de email no pueden superar aperturas.
    if clean["EmailClicks"] > clean["EmailOpens"]:
        raise ValueError("EmailClicks no puede ser mayor que EmailOpens.")

    return clean


def build_input_dataframe(payload: dict[str, Any], preprocessor) -> pd.DataFrame:
    """Construye DataFrame con columnas exactas esperadas por el preprocesador."""
    clean = validate_input(payload)
    cols = expected_columns(preprocessor)
    row = {col: clean.get(col, DEFAULT_INPUT.get(col, 0)) for col in cols}
    return pd.DataFrame([row])


def score_to_label(probability_pct: float) -> tuple[str, str, str]:
    """Devuelve (nivel, color, recomendación) según probabilidad en %."""
    if probability_pct >= 75:
        return (
            "ALTA PROBABILIDAD DE CONVERSIÓN",
            "green",
            "Escalar presupuesto en este segmento y canal.",
        )
    if probability_pct >= 45:
        return (
            "PROBABILIDAD MODERADA",
            "yellow",
            "Optimizar creatividades, CTR o segmentación antes de escalar inversión.",
        )
    return (
        "BAJA PROBABILIDAD DE CONVERSIÓN",
        "red",
        "Pausar o reorientar audiencia/canal para mejorar eficiencia.",
    )


def predict_conversion(payload: dict[str, Any], model, preprocessor) -> dict[str, Any]:
    """Ejecuta la predicción y devuelve un resultado estructurado."""
    clean = validate_input(payload)
    input_df = build_input_dataframe(clean, preprocessor)
    transformed = preprocessor.transform(input_df)
    probability = float(model.predict(transformed, verbose=0)[0][0])
    probability = min(max(probability, 0.0), 1.0)
    probability_pct = round(probability * 100, 2)

    level, color, recommendation = score_to_label(probability_pct)
    visits = max(int(clean["WebsiteVisits"]), 1)
    estimated_clicks = int(visits * (1 + float(clean["ClickThroughRate"])))
    cost_per_visit = round(float(clean["AdSpend"]) / visits, 2)

    return {
        "probability": probability,
        "probability_pct": probability_pct,
        "level": level,
        "color": color,
        "recommendation": recommendation,
        "estimated_clicks": estimated_clicks,
        "cost_per_visit": cost_per_visit,
        "input": clean,
    }


def format_result_markdown(result: dict[str, Any]) -> str:
    """Formatea el resultado para mostrarlo en la UI."""
    icon = {"green": "🟢", "yellow": "🟡", "red": "🔴"}.get(result["color"], "⚪")
    return (
        f"{icon} **{result['level']} ({result['probability_pct']}%)**\n\n"
        f"- Recomendación: {result['recommendation']}\n"
        f"- Costo estimado por visita: ${result['cost_per_visit']:,.2f}\n"
        f"- Interacciones proyectadas: ~{result['estimated_clicks']}"
    )
