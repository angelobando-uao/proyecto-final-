import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "interfaz-web.py"


@pytest.fixture(scope="module")
def interfaz():
    spec = importlib.util.spec_from_file_location("interfaz_web", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _inputs():
    return {
        "age": 35,
        "gender": "Female",
        "income": 65000,
        "campaign_channel": "Social Media",
        "campaign_type": "Conversion",
        "ad_spend": 2500,
        "ctr": 0.12,
        "conversion_rate": 0.08,
        "website_visits": 15,
        "pages_per_visit": 4.5,
        "time_on_site": 6.0,
        "social_shares": 20,
        "email_opens": 5,
        "email_clicks": 2,
        "previous_purchases": 2,
        "loyalty_points": 1500,
    }


def test_columnas_esperadas_derivan_del_preprocesador(interfaz):
    columnas = interfaz.COLUMNAS_ESPERADAS
    assert len(columnas) == 16
    assert "Conversion" not in columnas
    for col in ("Age", "Income", "CampaignChannel", "ClickThroughRate"):
        assert col in columnas


def test_simular_campana_muestra_probabilidad_final(interfaz):
    html = interfaz.simular_campana(**_inputs())
    assert "Probabilidad Estimada" in html
    assert "%" in html
    assert "Error al procesar" not in html


def test_simular_campana_renderiza_panel_de_error(interfaz, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("fallo-controlado")

    monkeypatch.setattr(interfaz.preprocessor, "transform", boom)
    html = interfaz.simular_campana(**_inputs())
    assert "Error al procesar la predicción" in html
    assert "fallo-controlado" in html
