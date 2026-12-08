from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from src.web import streamlit_logic as sl


def _base_payload():
    return dict(sl.DEFAULT_INPUT)


class DummyPreprocessor:
    feature_names_in_: ClassVar[list[str]] = [
        "Age",
        "Gender",
        "Income",
        "CampaignChannel",
        "CampaignType",
        "AdSpend",
        "ClickThroughRate",
        "ConversionRate",
        "WebsiteVisits",
        "PagesPerVisit",
        "TimeOnSite",
        "SocialShares",
        "EmailOpens",
        "EmailClicks",
        "PreviousPurchases",
        "LoyaltyPoints",
    ]

    def __init__(self):
        self.last_input = None

    def transform(self, X):
        self.last_input = X.copy()
        # return deterministic numeric matrix
        return np.ones((len(X), len(self.feature_names_in_)), dtype=float)


class DummyModel:
    def __init__(self, prob=0.8):
        self.prob = prob
        self.last_input = None

    def predict(self, X, verbose=0):
        self.last_input = X
        return np.array([[self.prob]], dtype=float)


def test_default_input_has_expected_keys():
    expected = {
        "Age",
        "Gender",
        "Income",
        "CampaignChannel",
        "CampaignType",
        "AdSpend",
        "ClickThroughRate",
        "ConversionRate",
        "WebsiteVisits",
        "PagesPerVisit",
        "TimeOnSite",
        "SocialShares",
        "EmailOpens",
        "EmailClicks",
        "PreviousPurchases",
        "LoyaltyPoints",
    }
    assert set(sl.DEFAULT_INPUT.keys()) == expected


def test_resolve_model_path_prefers_h5(tmp_path):
    (tmp_path / "marketing_dl_model.keras").write_text("k")
    h5 = tmp_path / "marketing_dl_model.h5"
    h5.write_text("h")
    assert sl.resolve_model_path(tmp_path) == h5


def test_resolve_model_path_falls_back_to_keras(tmp_path):
    keras = tmp_path / "marketing_dl_model.keras"
    keras.write_text("k")
    assert sl.resolve_model_path(tmp_path) == keras


def test_resolve_model_path_raises_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        sl.resolve_model_path(tmp_path)


def test_resolve_preprocessor_path_ok(tmp_path):
    p = tmp_path / "preprocessor.joblib"
    p.write_text("x")
    assert sl.resolve_preprocessor_path(tmp_path) == p


def test_resolve_preprocessor_path_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        sl.resolve_preprocessor_path(tmp_path)


def test_expected_columns_uses_preprocessor():
    pre = DummyPreprocessor()
    assert sl.expected_columns(pre) == pre.feature_names_in_


def test_expected_columns_fallback_without_attr():
    class NoCols:
        pass

    cols = sl.expected_columns(NoCols())
    assert "Age" in cols and "Gender" in cols


def test_validate_input_accepts_defaults():
    clean = sl.validate_input({})
    assert clean["Gender"] == "Female"
    assert clean["CampaignChannel"] == "Social Media"
    assert clean["Age"] == 35


def test_validate_input_rejects_bad_gender():
    p = _base_payload()
    p["Gender"] = "Other"
    with pytest.raises(ValueError, match="Gender"):
        sl.validate_input(p)


def test_validate_input_rejects_bad_channel():
    p = _base_payload()
    p["CampaignChannel"] = "TV"
    with pytest.raises(ValueError, match="CampaignChannel"):
        sl.validate_input(p)


def test_validate_input_rejects_bad_campaign_type():
    p = _base_payload()
    p["CampaignType"] = "Branding"
    with pytest.raises(ValueError, match="CampaignType"):
        sl.validate_input(p)


def test_validate_input_rejects_non_numeric_age():
    p = _base_payload()
    p["Age"] = "abc"
    with pytest.raises(ValueError, match="Age"):
        sl.validate_input(p)


def test_validate_input_rejects_age_out_of_range():
    p = _base_payload()
    p["Age"] = 10
    with pytest.raises(ValueError, match="Age"):
        sl.validate_input(p)


def test_validate_input_rejects_negative_income():
    p = _base_payload()
    p["Income"] = -1
    with pytest.raises(ValueError, match="Income"):
        sl.validate_input(p)


def test_validate_input_rejects_ctr_above_one():
    p = _base_payload()
    p["ClickThroughRate"] = 1.5
    with pytest.raises(ValueError, match="ClickThroughRate"):
        sl.validate_input(p)


def test_validate_input_rejects_conversion_rate_above_one():
    p = _base_payload()
    p["ConversionRate"] = 2
    with pytest.raises(ValueError, match="ConversionRate"):
        sl.validate_input(p)


def test_validate_input_rejects_email_clicks_greater_than_opens():
    p = _base_payload()
    p["EmailOpens"] = 2
    p["EmailClicks"] = 5
    with pytest.raises(ValueError, match="EmailClicks"):
        sl.validate_input(p)


def test_validate_input_accepts_equal_email_clicks_and_opens():
    p = _base_payload()
    p["EmailOpens"] = 3
    p["EmailClicks"] = 3
    clean = sl.validate_input(p)
    assert clean["EmailClicks"] == 3


def test_validate_input_casts_float_like_ints():
    p = _base_payload()
    p["Age"] = 35.7
    clean = sl.validate_input(p)
    assert clean["Age"] == 36
    assert isinstance(clean["Age"], int)


def test_validate_input_rejects_nan():
    p = _base_payload()
    p["AdSpend"] = np.nan
    with pytest.raises(ValueError, match="AdSpend"):
        sl.validate_input(p)


def test_validate_input_rejects_infinite():
    p = _base_payload()
    p["TimeOnSite"] = np.inf
    with pytest.raises(ValueError, match="TimeOnSite"):
        sl.validate_input(p)


def test_validate_input_rejects_empty_string():
    p = _base_payload()
    p["Income"] = ""
    with pytest.raises(ValueError, match="Income"):
        sl.validate_input(p)


def test_validate_input_rejects_none():
    p = _base_payload()
    p["LoyaltyPoints"] = None
    with pytest.raises(ValueError, match="LoyaltyPoints"):
        sl.validate_input(p)


def test_validate_input_allows_male():
    p = _base_payload()
    p["Gender"] = "Male"
    assert sl.validate_input(p)["Gender"] == "Male"


@pytest.mark.parametrize("channel", ["Social Media", "Email", "PPC", "SEO", "Referral"])
def test_validate_input_allows_channels(channel):
    p = _base_payload()
    p["CampaignChannel"] = channel
    assert sl.validate_input(p)["CampaignChannel"] == channel


@pytest.mark.parametrize("ctype", ["Conversion", "Awareness", "Consideration", "Retention"])
def test_validate_input_allows_campaign_types(ctype):
    p = _base_payload()
    p["CampaignType"] = ctype
    assert sl.validate_input(p)["CampaignType"] == ctype


def test_build_input_dataframe_columns_match_preprocessor():
    pre = DummyPreprocessor()
    df = sl.build_input_dataframe(_base_payload(), pre)
    assert list(df.columns) == pre.feature_names_in_
    assert len(df) == 1


def test_build_input_dataframe_uses_clean_values():
    pre = DummyPreprocessor()
    p = _base_payload()
    p["Age"] = 40
    df = sl.build_input_dataframe(p, pre)
    assert df.loc[0, "Age"] == 40


def test_build_input_dataframe_fills_missing_with_defaults():
    class PartialPre:
        feature_names_in_: ClassVar[list[str]] = ["Age", "Gender", "Income", "UnknownExtra"]

    df = sl.build_input_dataframe({"Age": 22, "Gender": "Male", "Income": 10}, PartialPre())
    assert df.loc[0, "UnknownExtra"] == 0
    assert df.loc[0, "Age"] == 22


def test_score_to_label_high():
    level, color, rec = sl.score_to_label(80)
    assert level == "ALTA PROBABILIDAD DE CONVERSIÓN"
    assert color == "green"
    assert "Escalar" in rec


def test_score_to_label_medium():
    level, color, rec = sl.score_to_label(50)
    assert level == "PROBABILIDAD MODERADA"
    assert color == "yellow"
    assert "Optimizar" in rec


def test_score_to_label_low():
    level, color, rec = sl.score_to_label(10)
    assert level == "BAJA PROBABILIDAD DE CONVERSIÓN"
    assert color == "red"
    assert "Pausar" in rec


def test_score_to_label_boundary_75():
    _, color, _ = sl.score_to_label(75)
    assert color == "green"


def test_score_to_label_boundary_45():
    _, color, _ = sl.score_to_label(45)
    assert color == "yellow"


def test_score_to_label_boundary_below_45():
    _, color, _ = sl.score_to_label(44.99)
    assert color == "red"


def test_predict_conversion_returns_structured_result():
    pre = DummyPreprocessor()
    model = DummyModel(prob=0.82)
    result = sl.predict_conversion(_base_payload(), model, pre)

    assert result["probability"] == pytest.approx(0.82)
    assert result["probability_pct"] == pytest.approx(82.0)
    assert result["color"] == "green"
    assert result["estimated_clicks"] > 0
    assert result["cost_per_visit"] > 0
    assert "input" in result


def test_predict_conversion_clamps_probability_above_one():
    pre = DummyPreprocessor()
    model = DummyModel(prob=1.5)
    result = sl.predict_conversion(_base_payload(), model, pre)
    assert result["probability"] == 1.0
    assert result["probability_pct"] == 100.0


def test_predict_conversion_clamps_probability_below_zero():
    pre = DummyPreprocessor()
    model = DummyModel(prob=-0.2)
    result = sl.predict_conversion(_base_payload(), model, pre)
    assert result["probability"] == 0.0
    assert result["probability_pct"] == 0.0


def test_predict_conversion_uses_preprocessor_transform():
    pre = DummyPreprocessor()
    model = DummyModel(prob=0.5)
    sl.predict_conversion(_base_payload(), model, pre)
    assert pre.last_input is not None
    assert isinstance(pre.last_input, pd.DataFrame)


def test_predict_conversion_passes_transformed_to_model():
    pre = DummyPreprocessor()
    model = DummyModel(prob=0.5)
    sl.predict_conversion(_base_payload(), model, pre)
    assert model.last_input is not None
    assert model.last_input.shape == (1, 16)


def test_predict_conversion_cost_per_visit():
    pre = DummyPreprocessor()
    model = DummyModel(prob=0.5)
    p = _base_payload()
    p["AdSpend"] = 1000
    p["WebsiteVisits"] = 20
    result = sl.predict_conversion(p, model, pre)
    assert result["cost_per_visit"] == 50.0


def test_predict_conversion_estimated_clicks():
    pre = DummyPreprocessor()
    model = DummyModel(prob=0.5)
    p = _base_payload()
    p["WebsiteVisits"] = 10
    p["ClickThroughRate"] = 0.2
    result = sl.predict_conversion(p, model, pre)
    assert result["estimated_clicks"] == 12


def test_predict_conversion_invalid_input_raises():
    pre = DummyPreprocessor()
    model = DummyModel(prob=0.5)
    p = _base_payload()
    p["Gender"] = "X"
    with pytest.raises(ValueError):
        sl.predict_conversion(p, model, pre)


def test_format_result_markdown_contains_level_and_pct():
    result = {
        "level": "ALTA PROBABILIDAD DE CONVERSIÓN",
        "probability_pct": 88.5,
        "color": "green",
        "recommendation": "Escalar",
        "cost_per_visit": 10.0,
        "estimated_clicks": 20,
    }
    text = sl.format_result_markdown(result)
    assert "ALTA PROBABILIDAD DE CONVERSIÓN" in text
    assert "88.5%" in text
    assert "Escalar" in text
    assert "🟢" in text


def test_format_result_markdown_yellow():
    result = {
        "level": "PROBABILIDAD MODERADA",
        "probability_pct": 50.0,
        "color": "yellow",
        "recommendation": "Optimizar",
        "cost_per_visit": 10.0,
        "estimated_clicks": 20,
    }
    assert "🟡" in sl.format_result_markdown(result)


def test_format_result_markdown_red():
    result = {
        "level": "BAJA PROBABILIDAD DE CONVERSIÓN",
        "probability_pct": 10.0,
        "color": "red",
        "recommendation": "Pausar",
        "cost_per_visit": 10.0,
        "estimated_clicks": 20,
    }
    assert "🔴" in sl.format_result_markdown(result)


def test_load_preprocessor_reads_joblib(tmp_path, monkeypatch):
    sentinel = object()
    captured = {}

    def fake_load(path):
        captured["path"] = path
        return sentinel

    monkeypatch.setattr(sl.joblib, "load", fake_load)
    p = tmp_path / "preprocessor.joblib"
    p.write_text("x")
    out = sl.load_preprocessor(tmp_path)
    assert out is sentinel
    assert captured["path"] == p


def test_load_model_uses_resolve_and_tf(monkeypatch, tmp_path):
    sentinel = object()
    captured = {}

    class FakeModels:
        @staticmethod
        def load_model(path):
            captured["path"] = path
            return sentinel

    class FakeKeras:
        models = FakeModels

    class FakeTF:
        keras = FakeKeras

    import sys
    import types

    fake_tf = types.ModuleType("tensorflow")
    fake_tf.keras = FakeKeras
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)

    model_path = tmp_path / "marketing_dl_model.h5"
    model_path.write_text("m")
    out = sl.load_model(tmp_path)
    assert out is sentinel
    assert captured["path"] == model_path


def test_validate_input_rejects_negative_adspend():
    p = _base_payload()
    p["AdSpend"] = -5
    with pytest.raises(ValueError, match="AdSpend"):
        sl.validate_input(p)


def test_validate_input_rejects_large_pages_per_visit():
    p = _base_payload()
    p["PagesPerVisit"] = 999
    with pytest.raises(ValueError, match="PagesPerVisit"):
        sl.validate_input(p)


def test_validate_input_rejects_negative_website_visits():
    p = _base_payload()
    p["WebsiteVisits"] = -1
    with pytest.raises(ValueError, match="WebsiteVisits"):
        sl.validate_input(p)


def test_predict_conversion_zero_visits_safe_cost():
    # WebsiteVisits bounded min 0; but if 0 our logic uses max(int(visits),1)
    pre = DummyPreprocessor()
    model = DummyModel(prob=0.4)
    p = _base_payload()
    p["WebsiteVisits"] = 0
    result = sl.predict_conversion(p, model, pre)
    assert result["cost_per_visit"] == float(p["AdSpend"])


def test_predict_conversion_returns_input_cleaned():
    pre = DummyPreprocessor()
    model = DummyModel(prob=0.4)
    p = _base_payload()
    p["Age"] = 30.2
    result = sl.predict_conversion(p, model, pre)
    assert result["input"]["Age"] == 30
