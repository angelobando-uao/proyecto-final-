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
    load_model,
    load_preprocessor,
    predict_conversion,
    validate_input,
)

st.set_page_config(
    page_title="Simulador de conversión en marketing",
    page_icon=":material/analytics:",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_resources():
    """Carga y cachea modelo y preprocesador."""
    preprocessor = load_preprocessor()
    model = load_model()
    return model, preprocessor


st.title("Simulador predictivo de conversión en marketing")
st.write(
    "Ajusta las variables de audiencia, canal e inversión y presiona "
    "**Calcular probabilidad de conversión** para obtener el diagnóstico del modelo."
)

try:
    model, preprocessor = get_resources()
except Exception as exc:
    st.error("No se pudieron cargar los artefactos del modelo.", icon=":material/error:")
    st.caption(str(exc))
    st.stop()

with st.expander("Detalles técnicos", expanded=False):
    st.caption(f"Columnas esperadas por el preprocesador: {expected_columns(preprocessor)}")

with st.form("simulacion_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Perfil del cliente")
        age = st.slider(
            "Edad",
            min_value=18,
            max_value=75,
            value=int(DEFAULT_INPUT["Age"]),
            step=1,
        )
        gender = st.segmented_control(
            "Género",
            options=["Female", "Male"],
            default=str(DEFAULT_INPUT["Gender"]),
        )
        income = st.number_input(
            "Ingresos anuales ($)",
            min_value=0,
            max_value=10_000_000,
            value=int(DEFAULT_INPUT["Income"]),
            step=1000,
        )
        previous_purchases = st.slider(
            "Compras previas",
            min_value=0,
            max_value=20,
            value=int(DEFAULT_INPUT["PreviousPurchases"]),
            step=1,
        )
        loyalty_points = st.number_input(
            "Puntos de lealtad",
            min_value=0,
            max_value=1_000_000,
            value=int(DEFAULT_INPUT["LoyaltyPoints"]),
            step=50,
        )

    with col2:
        st.subheader("Estrategia y canal")
        campaign_channel = st.segmented_control(
            "Canal de campaña",
            options=["Social Media", "Email", "PPC", "SEO", "Referral"],
            default=str(DEFAULT_INPUT["CampaignChannel"]),
        )
        campaign_type = st.segmented_control(
            "Tipo de campaña",
            options=["Conversion", "Awareness", "Consideration", "Retention"],
            default=str(DEFAULT_INPUT["CampaignType"]),
        )
        ad_spend = st.slider(
            "Inversión publicitaria / AdSpend ($)",
            min_value=100.0,
            max_value=10000.0,
            value=float(DEFAULT_INPUT["AdSpend"]),
            step=50.0,
        )
        ctr = st.slider(
            "Click-through rate (CTR)",
            min_value=0.01,
            max_value=0.30,
            value=float(DEFAULT_INPUT["ClickThroughRate"]),
            step=0.01,
        )
        conversion_rate = st.slider(
            "Tasa de conversión histórica",
            min_value=0.01,
            max_value=0.25,
            value=float(DEFAULT_INPUT["ConversionRate"]),
            step=0.01,
        )

    with col3:
        st.subheader("Interacción digital")
        website_visits = st.slider(
            "Visitas al sitio web",
            min_value=1,
            max_value=50,
            value=int(DEFAULT_INPUT["WebsiteVisits"]),
            step=1,
        )
        pages_per_visit = st.slider(
            "Páginas por visita",
            min_value=1.0,
            max_value=10.0,
            value=float(DEFAULT_INPUT["PagesPerVisit"]),
            step=0.5,
        )
        time_on_site = st.slider(
            "Tiempo en el sitio (min)",
            min_value=0.5,
            max_value=15.0,
            value=float(DEFAULT_INPUT["TimeOnSite"]),
            step=0.5,
        )
        social_shares = st.slider(
            "Compartidos en redes",
            min_value=0,
            max_value=100,
            value=int(DEFAULT_INPUT["SocialShares"]),
            step=1,
        )
        email_opens = st.slider(
            "Aperturas de email",
            min_value=0,
            max_value=20,
            value=int(DEFAULT_INPUT["EmailOpens"]),
            step=1,
        )
        email_clicks = st.slider(
            "Clics en email",
            min_value=0,
            max_value=15,
            value=int(DEFAULT_INPUT["EmailClicks"]),
            step=1,
        )

    submitted = st.form_submit_button(
        "Calcular probabilidad de conversión",
        type="primary",
        icon=":material/calculate:",
    )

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
        st.error("Error al procesar la predicción.", icon=":material/error:")
        st.caption(str(exc))
        st.stop()

    st.subheader("Resultado")
    result_body = (
        f"**Recomendación:** {result['recommendation']}\n\n"
        f"- Costo estimado por visita: ${result['cost_per_visit']:,.2f}\n"
        f"- Interacciones proyectadas: ~{result['estimated_clicks']}"
    )
    result_title = f"{result['level']} ({result['probability_pct']}%)"
    if result["color"] == "green":
        st.success(result_body, icon=":material/check_circle:", title=result_title)
    elif result["color"] == "yellow":
        st.warning(result_body, icon=":material/warning:", title=result_title)
    else:
        st.error(result_body, icon=":material/cancel:", title=result_title)

    m1, m2, m3 = st.columns(3)
    m1.metric("Probabilidad", f"{result['probability_pct']}%")
    m2.metric("Costo estimado por visita", f"${result['cost_per_visit']:,.2f}")
    m3.metric("Interacciones proyectadas", f"~{result['estimated_clicks']}")

    with st.expander("Ver datos enviados"):
        st.json(result["input"])
        st.dataframe(build_input_dataframe(result["input"], preprocessor), width="stretch")
