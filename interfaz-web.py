import os
from pathlib import Path

# Silenciar mensajes informativos de TensorFlow y oneDNN
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from dotenv import load_dotenv

# Cargar credenciales y configuración desde .env (nunca se versiona).
load_dotenv(Path(__file__).resolve().with_name(".env"))

import gradio as gr
import joblib
import pandas as pd
import tensorflow as tf
from src.config.network import get_bind_host
from url_audit import audit_url, render_html as render_url_audit

# 1. CARGAR ARTEFACTOS (Soporta .h5 o .keras automáticamente)
BUNDLE_DIR = 'marketing_ai_bundle'
preprocessor = joblib.load(os.path.join(BUNDLE_DIR, 'preprocessor.joblib'))

ruta_h5 = os.path.join(BUNDLE_DIR, 'marketing_dl_model.h5')
ruta_keras = os.path.join(BUNDLE_DIR, 'marketing_dl_model.keras')
model = tf.keras.models.load_model(ruta_h5 if os.path.exists(ruta_h5) else ruta_keras)

# Extraer dinámicamente las columnas exactas que espera el preprocesador
COLUMNAS_ESPERADAS = list(preprocessor.feature_names_in_)

# 2. FUNCIÓN DE INFERENCIA CON MANEJO DE ERRORES Y PANEL VISUAL
def simular_campana(
    age, gender, income, campaign_channel, campaign_type,
    ad_spend, ctr, conversion_rate, website_visits, pages_per_visit,
    time_on_site, social_shares, email_opens, email_clicks,
    previous_purchases, loyalty_points
):
    try:
        # Mapa completo de valores ingresados
        mapa_valores = {
            'Age': age,
            'Gender': gender,
            'Income': income,
            'CampaignChannel': campaign_channel,
            'CampaignType': campaign_type,
            'AdSpend': ad_spend,
            'ClickThroughRate': ctr,
            'ConversionRate': conversion_rate,
            'WebsiteVisits': website_visits,
            'PagesPerVisit': pages_per_visit,
            'TimeOnSite': time_on_site,
            'SocialShares': social_shares,
            'EmailOpens': email_opens,
            'EmailClicks': email_clicks,
            'PreviousPurchases': previous_purchases,
            'LoyaltyPoints': loyalty_points
        }

        # Construir el DataFrame respetando exactamente el orden y columnas del entrenamiento
        fila = {col: mapa_valores.get(col, 0) for col in COLUMNAS_ESPERADAS}
        datos_entrada = pd.DataFrame([fila])

        # Preprocesar y predecir
        X_proc = preprocessor.transform(datos_entrada)
        probabilidad = float(model.predict(X_proc, verbose=0)[0][0])
        porcentaje = round(probabilidad * 100, 2)

        # Cálculo estimado de impacto operativo
        clics_estimados = int(website_visits * (1 + ctr))
        costo_por_visita = round(ad_spend / max(website_visits, 1), 2)

        # Semáforo estratégico
        if porcentaje >= 75:
            color = "#16a34a"
            fondo = "#dcfce7"
            estado = "🟢 ALTA PROBABILIDAD DE CONVERSIÓN"
            accion = "Escalar presupuesto (AdSpend) en este segmento y canal."
        elif porcentaje >= 45:
            color = "#ca8a04"
            fondo = "#fef9c3"
            estado = "🟡 PROBABILIDAD MODERADA"
            accion = "Optimizar creatividades, CTR o segmentación antes de aumentar inversión."
        else:
            color = "#dc2626"
            fondo = "#fee2e2"
            estado = "🔴 BAJA PROBABILIDAD DE CONVERSIÓN"
            accion = "Pausar campaña o reorientar presupuesto hacia canales con mejor desempeño."

        # Renderizar tarjeta HTML clara con todos los resultados
        html_resultado = f"""
        <div style="background-color: {fondo}; border-left: 6px solid {color}; padding: 20px; border-radius: 8px; font-family: sans-serif; color: #1f2937;">
            <h2 style="margin-top: 0; color: {color};">{estado}</h2>
            <p style="font-size: 24px; font-weight: bold; margin: 10px 0;">
                Probabilidad Estimada: {porcentaje}%
            </p>
            <hr style="border: 0; border-top: 1px solid #cbd5e1; margin: 12px 0;">
            <p style="margin: 6px 0;"><strong>📌 Decisión Recomendada:</strong> {accion}</p>
            <p style="margin: 6px 0;"><strong>💰 Inversión Simulada:</strong> ${ad_spend:,.2f} | <strong>Costo estimado por visita:</strong> ${costo_por_visita:,.2f}</p>
            <p style="margin: 6px 0;"><strong>📢 Canal / Tipo:</strong> {campaign_channel} ({campaign_type}) | <strong>Tráfico proyectado:</strong> ~{clics_estimados} interacciones</p>
        </div>
        """
        return html_resultado

    except Exception as e:
        return f"""
        <div style="background-color: #fee2e2; border-left: 6px solid #dc2626; padding: 15px; border-radius: 8px; color: #991b1b;">
            <strong>⚠️ Error al procesar la predicción:</strong> {str(e)}<br>
            <small>Columnas esperadas por el modelo: {COLUMNAS_ESPERADAS}</small>
        </div>
        """


# 2b. DIAGNÓSTICO DE MARKETING DIGITAL A PARTIR DE UNA URL
def diagnosticar_url(url):
    try:
        resultado = audit_url(url)
        return render_url_audit(resultado)
    except Exception as e:
        return f"""
        <div style="background-color: #fee2e2; border-left: 6px solid #dc2626; padding: 15px; border-radius: 8px; color: #991b1b;">
            <strong>⚠️ Error al analizar la URL:</strong> {str(e)}
        </div>
        """

# 3. INTERFAZ GRÁFICA INTERACTIVA
with gr.Blocks(title="Simulador IA de Campañas") as demo:
    gr.Markdown("# 🚀 Simulador Predictivo de Conversión en Marketing (Deep Learning)")
    gr.Markdown("Configura las variables de audiencia, canal e inversión y presiona **Calcular** para obtener el diagnóstico del modelo neuronal.")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 👤 Perfil del Cliente")
            age = gr.Slider(18, 75, value=35, step=1, label="Edad")
            gender = gr.Dropdown(["Male", "Female"], value="Female", label="Género")
            income = gr.Number(value=65000, label="Ingresos Anuales ($)")
            previous_purchases = gr.Slider(0, 20, value=2, step=1, label="Compras Previas")
            loyalty_points = gr.Number(value=1500, label="Puntos de Lealtad")

        with gr.Column():
            gr.Markdown("### 📢 Estrategia y Canal")
            campaign_channel = gr.Dropdown(["Social Media", "Email", "PPC", "SEO", "Referral"], value="Social Media", label="Canal de Campaña")
            campaign_type = gr.Dropdown(["Conversion", "Awareness", "Consideration", "Retention"], value="Conversion", label="Tipo de Campaña")
            ad_spend = gr.Slider(100, 10000, value=2500, step=50, label="Inversión Publicitaria / AdSpend ($)")
            ctr = gr.Slider(0.01, 0.30, value=0.12, step=0.01, label="Click-Through Rate (CTR)")
            conversion_rate = gr.Slider(0.01, 0.25, value=0.08, step=0.01, label="Tasa de Conversión Histórica")

        with gr.Column():
            gr.Markdown("### 📊 Interacción Digital")
            website_visits = gr.Slider(1, 50, value=15, step=1, label="Visitas al Sitio Web")
            pages_per_visit = gr.Slider(1.0, 10.0, value=4.5, step=0.5, label="Páginas por Visita")
            time_on_site = gr.Slider(0.5, 15.0, value=6.0, step=0.5, label="Tiempo en el Sitio (min)")
            social_shares = gr.Slider(0, 100, value=20, step=1, label="Compartidos en Redes")
            email_opens = gr.Slider(0, 20, value=5, step=1, label="Aperturas de Email")
            email_clicks = gr.Slider(0, 15, value=2, step=1, label="Clics en Email")

    # Botón y panel de resultado juntos al final: el resultado aparece donde el usuario hace clic.
    btn_predecir = gr.Button("Calcular Probabilidad de Conversión", variant="primary", size="lg")
    salida_resultado = gr.HTML(
        value="""
        <div style="background-color: #f1f5f9; border-left: 6px solid #64748b; padding: 16px; border-radius: 8px; color: #334155;">
            ⏳ <strong>Listo para simular:</strong> Ajusta los controles arriba y haz clic en <em>Calcular Probabilidad de Conversión</em>.
        </div>
        """
    )

    # Conectar botón con la función de predicción
    btn_predecir.click(
        fn=simular_campana,
        inputs=[
            age, gender, income, campaign_channel, campaign_type,
            ad_spend, ctr, conversion_rate, website_visits, pages_per_visit,
            time_on_site, social_shares, email_opens, email_clicks,
            previous_purchases, loyalty_points
        ],
        outputs=salida_resultado
    )

    gr.Markdown("---")
    gr.Markdown("## 🔗 Diagnóstico de sitio web o canal social")
    gr.Markdown(
        "Pega la URL pública de una página o perfil social. El sistema descarga el contenido y "
        "evalúa señales reales (SEO, mobile, llamados a la acción, analítica y presencia social) "
        "para generar un puntaje y recomendaciones."
    )
    with gr.Row():
        url_input = gr.Textbox(
            label="URL a analizar",
            placeholder="https://tu-sitio.com o https://instagram.com/tu-cuenta",
            scale=4,
        )
        url_btn = gr.Button("Analizar URL", variant="primary", scale=1)

    url_output = gr.HTML(
        value="""
        <div style="background-color: #f1f5f9; border-left: 6px solid #64748b; padding: 16px; border-radius: 8px; color: #334155;">
            ⏳ <strong>Listo para analizar:</strong> Ingresa una URL y haz clic en <em>Analizar URL</em>.
        </div>
        """
    )
    url_btn.click(fn=diagnosticar_url, inputs=url_input, outputs=url_output)
    url_input.submit(fn=diagnosticar_url, inputs=url_input, outputs=url_output)

def credenciales_auth():
    """Lee usuario y contraseña desde el entorno cargado de .env."""
    usuario = os.environ.get("APP_USER", "").strip()
    password = os.environ.get("APP_PASSWORD", "")
    if not usuario or not password:
        raise SystemExit(
            "Faltan credenciales de acceso. Define APP_USER y APP_PASSWORD en el "
            "archivo .env (puedes basarte en .env.example)."
        )
    return usuario, password


if __name__ == "__main__":
    # share=True requiere internet y falla si no hay conexión (dejaba la app colgada).
    # Por defecto se sirve en local; activa el enlace público con GRADIO_SHARE=1.
    share = os.environ.get("GRADIO_SHARE", "0").lower() in ("1", "true", "yes")
    launch_kwargs = {
        "server_name": get_bind_host("GRADIO_SERVER_NAME"),
        "share": share,
        "inbrowser": True,
        "auth": credenciales_auth(),
        "auth_message": "Inicia sesión con las credenciales configuradas en el archivo .env.",
    }
    # Si no se fija puerto, Gradio elige uno libre (evita fallos si 7860 está ocupado/reservado).
    port = os.environ.get("GRADIO_SERVER_PORT")
    if port:
        launch_kwargs["server_port"] = int(port)
    demo.launch(**launch_kwargs)