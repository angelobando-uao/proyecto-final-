from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from src.data.loader import get_dataset_summary, load_marketing_data, validate_marketing_data
from src.model.transformer_model import (
    TransformerConfig,
    evaluate_model,
    load_model_bundle,
    predict_proba,
    save_model_bundle,
    train_transformer,
)
from src.preprocessing.cleaner import (
    DEFAULT_TARGET,
    clean_marketing_data,
    prepare_data,
    transform_new_data,
)

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "digital_marketing_campaign_dataset.csv"
BUNDLE_DIR = BASE_DIR / "artifacts" / "model_bundle"


def _safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return float(default)


def compute_marketing_report(df: pd.DataFrame) -> dict[str, Any]:
    report: dict[str, Any] = {}
    total = len(df)
    conv_col = "Conversion" if "Conversion" in df.columns else None
    conversions = int(df[conv_col].sum()) if conv_col else 0
    report["total_records"] = total
    report["conversions"] = conversions
    report["conversion_rate"] = round((conversions / total) * 100, 2) if total else 0.0

    if "AdSpend" in df.columns:
        ad_spend = pd.to_numeric(df["AdSpend"], errors="coerce")
        report["avg_ad_spend"] = round(float(ad_spend.mean()), 2)
        report["total_ad_spend"] = round(float(ad_spend.sum()), 2)
    if "ClickThroughRate" in df.columns:
        ctr = pd.to_numeric(df["ClickThroughRate"], errors="coerce")
        report["avg_ctr"] = round(float(ctr.mean()) * 100, 4)
    if "ROI" in df.columns:
        roi = pd.to_numeric(df["ROI"], errors="coerce")
        report["avg_roi"] = round(float(roi.mean()), 4)
    elif "ConversionRate" in df.columns and "AdSpend" in df.columns:
        cr = pd.to_numeric(df["ConversionRate"], errors="coerce")
        spend = pd.to_numeric(df["AdSpend"], errors="coerce").replace(0, np.nan)
        report["efficiency_index"] = round(float((cr / spend).mean() * 100000), 4)

    if "CampaignChannel" in df.columns and conv_col:
        grouped = (
            df.groupby("CampaignChannel")[conv_col]
            .agg(["mean", "count", "sum"])
            .reset_index()
            .sort_values("mean", ascending=False)
        )
        report["channel_performance"] = [
            {
                "channel": str(row["CampaignChannel"]),
                "conversion_rate": round(float(row["mean"]) * 100, 2),
                "records": int(row["count"]),
                "conversions": int(row["sum"]),
            }
            for _, row in grouped.iterrows()
        ]

    if "CampaignType" in df.columns and conv_col:
        grouped = df.groupby("CampaignType")[conv_col].mean().sort_values(ascending=False)
        report["campaign_type_performance"] = [
            {"type": str(k), "conversion_rate": round(float(v) * 100, 2)}
            for k, v in grouped.items()
        ]
    return report


def recommend_content(report: dict[str, Any], df: pd.DataFrame) -> list[dict[str, str]]:
    recs: list[dict[str, str]] = []
    channels = report.get("channel_performance", [])
    if channels:
        best = channels[0]
        worst = channels[-1]
        recs.append(
            {
                "title": "Escalar canal de mejor rendimiento",
                "priority": "Alta",
                "action": (
                    f"Incrementar presupuesto en {best['channel']} "
                    f"(tasa de conversión {best['conversion_rate']}%)."
                ),
                "rationale": "El canal líder muestra mejor eficiencia de conversión histórica.",
            }
        )
        if len(channels) > 1:
            recs.append(
                {
                    "title": "Optimizar canal con bajo rendimiento",
                    "priority": "Media",
                    "action": (
                        f"Ejecutar test A/B creativo en {worst['channel']} y revisar segmentación."
                    ),
                    "rationale": (
                        f"{worst['channel']} presenta la menor tasa de conversión "
                        f"({worst['conversion_rate']}%)."
                    ),
                }
            )

    if "ClickThroughRate" in df.columns:
        avg_ctr = float(pd.to_numeric(df["ClickThroughRate"], errors="coerce").mean())
        if avg_ctr < 0.1:
            recs.append(
                {
                    "title": "Mejorar CTR con creatividades nuevas",
                    "priority": "Alta",
                    "action": (
                        "Probar titulares orientados a beneficio y hooks visuales "
                        "en los primeros 3 segundos."
                    ),
                    "rationale": f"CTR promedio bajo ({avg_ctr * 100:.2f}%).",
                }
            )
        else:
            recs.append(
                {
                    "title": "Aprovechar CTR saludable",
                    "priority": "Media",
                    "action": ("Escalar variantes creativas con mejor CTR a audiencias lookalike."),
                    "rationale": f"CTR promedio aceptable ({avg_ctr * 100:.2f}%).",
                }
            )

    if "EmailOpens" in df.columns and "EmailClicks" in df.columns:
        opens = pd.to_numeric(df["EmailOpens"], errors="coerce").replace(0, np.nan)
        clicks = pd.to_numeric(df["EmailClicks"], errors="coerce")
        rate = float((clicks / opens).mean())
        if np.isfinite(rate) and rate < 0.2:
            recs.append(
                {
                    "title": "Optimizar emails",
                    "priority": "Media",
                    "action": (
                        "Simplificar copy, usar 1 CTA principal y personalizar asunto por segmento."
                    ),
                    "rationale": (
                        "La tasa clic/apertura sugiere fricción en el contenido del email."
                    ),
                }
            )

    if "TimeOnSite" in df.columns:
        t = float(pd.to_numeric(df["TimeOnSite"], errors="coerce").mean())
        if t < 5:
            recs.append(
                {
                    "title": "Mejorar landing page",
                    "priority": "Alta",
                    "action": (
                        "Crear landing con propuesta de valor clara, prueba social "
                        "y CTA visible above-the-fold."
                    ),
                    "rationale": f"Tiempo en sitio promedio bajo ({t:.2f} min).",
                }
            )

    if not recs:
        recs.append(
            {
                "title": "Recolectar más señales",
                "priority": "Baja",
                "action": "Cargar más datos de campañas para generar recomendaciones más precisas.",
                "rationale": "No hay suficientes métricas para recomendaciones específicas.",
            }
        )
    return recs[:6]


def build_app(data_path: Path | None = None) -> Flask:
    app = Flask(__name__)
    app.config["DATA_PATH"] = str(data_path or DATA_PATH)
    app.config["BUNDLE_DIR"] = str(BUNDLE_DIR)
    app.config["LAST_REPORT"] = None
    app.config["MODEL_METRICS"] = None

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok"})

    @app.post("/api/load")
    def api_load():
        try:
            if "file" in request.files and request.files["file"].filename:
                file = request.files["file"]
                df = pd.read_csv(file)
            else:
                payload = request.get_json(silent=True) or {}
                source = payload.get("path", app.config["DATA_PATH"])
                df = load_marketing_data(source)
            issues = validate_marketing_data(df)
            summary = get_dataset_summary(df)
            summary["issues"] = issues
            summary["preview"] = df.head(10).fillna("").to_dict(orient="records")
            return jsonify({"ok": True, "summary": summary})
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 400

    @app.post("/api/train")
    def api_train():
        try:
            if "file" in request.files and request.files["file"].filename:
                df = pd.read_csv(request.files["file"])
            else:
                payload = request.get_json(silent=True) or {}
                source = payload.get("path", app.config["DATA_PATH"])
                df = load_marketing_data(source)

            config = TransformerConfig(epochs=6, batch_size=32, d_model=16, num_heads=4, ff_dim=32)
            prepared = prepare_data(df, target=DEFAULT_TARGET)
            model, _ = train_transformer(
                prepared.X_train_proc,
                prepared.y_train,
                prepared.X_test_proc,
                prepared.y_test,
                config=config,
                verbose=0,
            )
            metrics = evaluate_model(model, prepared.X_test_proc, prepared.y_test)
            save_model_bundle(model, prepared.preprocessor, config, app.config["BUNDLE_DIR"])
            app.config["MODEL_METRICS"] = metrics
            return jsonify(
                {
                    "ok": True,
                    "metrics": metrics,
                    "features": len(prepared.feature_names),
                }
            )
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 400

    @app.post("/api/report")
    def api_report():
        try:
            if "file" in request.files and request.files["file"].filename:
                df = pd.read_csv(request.files["file"])
            else:
                payload = request.get_json(silent=True) or {}
                if "records" in payload:
                    df = pd.DataFrame(payload["records"])
                else:
                    source = payload.get("path", app.config["DATA_PATH"])
                    df = load_marketing_data(source)
            cleaned = clean_marketing_data(df)
            report = compute_marketing_report(cleaned)
            recs = recommend_content(report, cleaned)
            app.config["LAST_REPORT"] = {"report": report, "recommendations": recs}
            return jsonify({"ok": True, "report": report, "recommendations": recs})
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 400

    @app.post("/api/predict")
    def api_predict():
        try:
            payload = request.get_json(silent=True) or {}
            records = payload.get("records")
            if not records:
                return jsonify({"ok": False, "error": "No records provided"}), 400
            model, preprocessor, _ = load_model_bundle(app.config["BUNDLE_DIR"])
            df = pd.DataFrame(records)
            if DEFAULT_TARGET in df.columns:
                df = df.drop(columns=[DEFAULT_TARGET])
            X_proc = transform_new_data(preprocessor, df)
            probs = predict_proba(model, X_proc)
            return jsonify({"ok": True, "probabilities": [round(float(p), 6) for p in probs]})
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 400

    return app


app = build_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
