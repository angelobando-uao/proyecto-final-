"""Lógica pura de análisis y recomendaciones de marketing.

Estas funciones no dependen de Flask ni de Streamlit, de modo que ambas
interfaces comparten exactamente el mismo comportamiento.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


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


def recommend_from_audit(audit: dict[str, Any]) -> list[dict[str, str]]:
    recs: list[dict[str, str]] = []
    for r in (audit.get("recommendations") or [])[:6]:
        recs.append(
            {
                "title": r.get("title", "Mejora recomendada"),
                "priority": r.get("priority", "Media"),
                "action": r.get("action", ""),
                "rationale": r.get("why", ""),
                "source": "diagnostico_url",
            }
        )
    if not recs and audit.get("ok"):
        recs.append(
            {
                "title": "Mantener buenas prácticas",
                "priority": "Baja",
                "action": "Monitorea métricas semanalmente y prueba nuevas creatividades.",
                "rationale": "El diagnóstico no detectó brechas críticas.",
                "source": "diagnostico_url",
            }
        )
    return recs


def generate_campaign_texts(
    report: dict[str, Any] | None, audit: dict[str, Any] | None
) -> list[dict[str, str]]:
    texts: list[dict[str, str]] = []
    brand = "tu marca"
    if audit and audit.get("ok"):
        brand = (audit.get("platform") or "tu marca").replace("www.", "")
    best_channel = "digital"
    if report:
        channels = report.get("channel_performance") or []
        if channels:
            best_channel = channels[0].get("channel", "digital")

    texts.append(
        {
            "channel": best_channel,
            "objective": "Awareness",
            "headline": f"Descubre lo que {brand} puede hacer por ti",
            "copy": (
                f"En {brand} convertimos visitas en clientes. Conoce nuestra propuesta "
                "y da el siguiente paso hoy."
            ),
            "cta": "Conoce más",
        }
    )
    texts.append(
        {
            "channel": best_channel,
            "objective": "Consideración",
            "headline": "Resultados reales, decisiones inteligentes",
            "copy": (
                "Optimiza tu estrategia con mensajes claros, oferta de valor visible "
                "y una experiencia pensada para convertir."
            ),
            "cta": "Quiero más información",
        }
    )
    texts.append(
        {
            "channel": "Email",
            "objective": "Conversión",
            "headline": "¿Listo para mejorar tus resultados?",
            "copy": (
                f"Hola, vimos tu interés en {brand}. Te compartimos una propuesta "
                "personalizada para impulsar tu próxima campaña."
            ),
            "cta": "Agenda una demo",
        }
    )

    if audit and audit.get("ok"):
        signals = audit.get("signals") or {}
        if not signals.get("tracking"):
            texts.append(
                {
                    "channel": "Landing/Ads",
                    "objective": "Captura de leads",
                    "headline": "Mide cada clic. Mejora cada campaña.",
                    "copy": (
                        "Activa tu medición y convierte datos en decisiones. Empieza "
                        "con una landing enfocada en un solo objetivo."
                    ),
                    "cta": "Empieza ahora",
                }
            )
        if signals.get("ctas", 0) == 0:
            texts.append(
                {
                    "channel": "Web",
                    "objective": "Acción directa",
                    "headline": "Haz que tu visita cuente",
                    "copy": (
                        "Una oferta clara y un llamado a la acción visible pueden "
                        "transformar tu tráfico en oportunidades reales."
                    ),
                    "cta": "Contáctanos",
                }
            )

    if report:
        cr = report.get("conversion_rate", 0)
        if cr < 10:
            texts.append(
                {
                    "channel": "Social Ads",
                    "objective": "Conversión",
                    "headline": "Menos fricción, más conversiones",
                    "copy": (
                        "Prueba un mensaje directo con beneficio concreto, prueba social "
                        "y un CTA único. Mide y ajusta rápido."
                    ),
                    "cta": "Probar ahora",
                }
            )
    return texts[:6]
