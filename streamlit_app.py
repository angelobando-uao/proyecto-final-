"""Aplicación web Streamlit para simulación de conversión de marketing.

Ejecutar con:
    uv run streamlit run streamlit_app.py
"""

from __future__ import annotations

import streamlit as st

from src.web.streamlit_logic import (
    DEFAULT_INPUT,
    build_input_dataframe,
    expected_columns,
    format_result_markdown,
    load_model,
    load_preprocessor,
    predict_conversion,
    validate_input,
)

st.set_page_config(page_title="Simulador IA de Campañas", page_icon="🚀", layout="wide")


@st.cache_resource(show_spinner=False)
def get_resources():
    """Carga y cachea modelo y preprocesador."""
    preprocessor = load_preprocessor()
    model = load_model()
    return model, preprocessor


def main() -> None:
    st.title("🚀 Simulador Predictivo de Conversión en Marketing (Deep Learning)")
    st.write(
        "Ajusta las variables de audiencia, canal e inversión y presiona "
        "**Calcular probabilidad** para obtener el diagnóstico del modelo."
    )

    try:
        model, preprocessor = get_resources()
    except Exception as exc:
        st.error(f"No se pudieron cargar los artefactos del modelo: {exc}")
        st.stop()

    with st.expander("Detalles técnicos", expanded=False):
        st.caption(f"Columnas esperadas por el preprocesador: {expected_columns(preprocessor)}")

    with st.form("simulacion_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("👤 Perfil del cliente")
            age = st.slider("Edad", min_value=18, max_value=75, value=int(DEFAULT_INPUT["Age"]), step=1)
            gender = st.selectbox("Género", options=["Female", "Male"], index=0)
            income = st.number_input(
                "Ingresos anuales ($)", min_value=0, max_value=10_000_000, value=int(DEFAULT_INPUT["Income"]), step=1000
            )
            previous_purchases = st.slider("Compras previas", 0, 20, int(DEFAULT_INPUT["PreviousPurchases"]), 1)
            loyalty_points = st.number_input(
                "Puntos de lealtad", min_value=0, max_value=1_000_000, value=int(DEFAULT_INPUT["LoyaltyPoints"]), step=50
            )

        with col2:
            st.subheader("📢 Estrategia y canal")
            campaign_channel = st.selectbox(
                "Canal de campaña",
                options=["Social Media", "Email", "PPC", "SEO", "Referral"],
                index=0,
            )
            campaign_type = st.selectbox(
                "Tipo de campaña",
                options=["Conversion", "Awareness", "Consideration", "Retention"],
                index=0,
            )
            ad_spend = st.slider("Inversión publicitaria / AdSpend ($)", 100.0, 10000.0, float(DEFAULT_INPUT["AdSpend"]), 50.0)
            ctr = st.slider("Click-Through Rate (CTR)", 0.01, 0.30, float(DEFAULT_INPUT["ClickThroughRate"]), 0.01)
            conversion_rate = st.slider(
                "Tasa de conversión histórica", 0.01, 0.25, float(DEFAULT_INPUT["ConversionRate"]), 0.01
            )

        with col3:
            st.subheader("📊 Interacción digital")
            website_visits = st.slider("Visitas al sitio web", 1, 50, int(DEFAULT_INPUT["WebsiteVisits"]), 1)
            pages_per_visit = st.slider("Páginas por visita", 1.0, 10.0, float(DEFAULT_INPUT["PagesPerVisit"]), 0.5)
            time_on_site = st.slider("Tiempo en el sitio (min)", 0.5, 15.0, float(DEFAULT_INPUT["TimeOnSite"]), 0.5)
            social_shares = st.slider("Compartidos en redes", 0, 100, int(DEFAULT_INPUT["SocialShares"]), 1)
            email_opens = st.slider("Aperturas de email", 0, 20, int(DEFAULT_INPUT["EmailOpens"]), 1)
            email_clicks = st.slider("Clics en email", 0, 15, int(DEFAULT_INPUT["EmailClicks"]), 1)

        submitted = st.form_submit_button("Calcular probabilidad de conversión", type="primary")

    if submitted:
        payload = {
            "Age": age,
            "Gender": gender,
            "Income": income,
            "CampaignChannel": campaign_channel,
            "CampaignType": campaign_type,
            "AdSpend": ad_spend,
            "ClickThroughRate": ctr,
            "ConversionRate": conversion_rate,
            "WebsiteVisits": website_visits,
            "PagesPerVisit": pages_per_visit,
            "TimeOnSite": time_on_site,
            "SocialShares": social_shares,
            "EmailOpens": email_opens,
            "EmailClicks": email_clicks,
            "PreviousPurchases": previous_purchases,
            "LoyaltyPoints": loyalty_points,
        }
        try:
            clean = validate_input(payload)
            result = predict_conversion(clean, model, preprocessor)
        except Exception as exc:
            st.error(f"Error al procesar la predicción: {exc}")
            return

        st.subheader("Resultado")
        if result["color"] == "green":
            st.success(format_result_markdown(result))
        elif result["color"] == "yellow":
            st.warning(format_result_markdown(result))
        else:
            st.error(format_result_markdown(result))

        m1, m2, m3 = st.columns(3)
        m1.metric("Probabilidad", f"{result['probability_pct']}%")
        m2.metric("Costo estimado por visita", f"${result['cost_per_visit']:,.2f}")
        m3.metric("Interacciones proyectadas", f"~{result['estimated_clicks']}")

        with st.expander("Ver datos enviados"):
            st.json(result["input"])
            st.dataframe(build_input_dataframe(result["input"], preprocessor))


if __name__ == "__main__":
    main()
