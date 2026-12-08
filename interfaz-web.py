import joblib
import pandas as pd
import tensorflow as tf
import gradio as gr

# 1. CARGAR ARTEFACTOS ENTRENADOS (Solo ocurre una vez al arrancar)
preprocessor = joblib.load('marketing_ai_bundle/preprocessor.joblib')
model = tf.keras.models.load_model('marketing_ai_bundle/marketing_dl_model.keras')

# 2. FUNCIÓN DE INFERENCIA Y SIMULACIÓN
def simular_campana(
    age, gender, income, campaign_channel, campaign_type,
    ad_spend, ctr, conversion_rate, website_visits, pages_per_visit,
    time_on_site, social_shares, email_opens, email_clicks,
    previous_purchases, loyalty_points
):
    # Construir DataFrame con la estructura exacta esperada por el Pipeline
    datos_entrada = pd.DataFrame([{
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
    }])

    # Preprocesar y predecir con la red neuronal
    X_proc = preprocessor.transform(datos_entrada)
    probabilidad = float(model.predict(X_proc, verbose=0)[0][0])
    porcentaje = round(probabilidad * 100, 2)

    # Lógica de recomendación estratégica
    if porcentaje >= 75:
        veredicto = f"🟢 ALTA PROBABILIDAD DE CONVERSIÓN ({porcentaje}%)\nRecomendación: Escalar presupuesto en este segmento."
    elif porcentaje >= 45:
        veredicto = f"🟡 PROBABILIDAD MODERADA ({porcentaje}%)\nRecomendación: Optimizar creatividades o ajustar puja antes de escalar."
    else:
        veredicto = f"🔴 BAJA PROBABILIDAD ({porcentaje}%)\nRecomendación: Pausar o reorientar audiencia/canal."

    return veredicto

# 3. INTERFAZ GRÁFICA INTERACTIVA (GRADIO)
with gr.Blocks(theme=gr.themes.Soft(), title="Simulador IA de Campañas") as demo:
    gr.Markdown("# 🚀 Simulador Predictivo de Conversión en Marketing (Deep Learning)")
    gr.Markdown("Ajusta los parámetros del segmento, canal e inversión para estimar la probabilidad de conversión en tiempo real.")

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

    btn_predecir = gr.Button("Calcular Probabilidad de Conversión", variant="primary")
    salida_resultado = gr.Textbox(label="Diagnóstico del Modelo Neuronal", lines=3)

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

if __name__ == "__main__":
    demo.launch(share=True) 