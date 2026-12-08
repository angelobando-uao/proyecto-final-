import numpy as np
import pandas as pd
import pytest

from src.data.loader import get_dataset_summary, load_marketing_data
from src.preprocessing.cleaner import clean_marketing_data, prepare_data
from src.web.app import compute_marketing_report, recommend_content


# Extra loader tests

def test_load_preserves_columns(tmp_path, sample_df):
    path = tmp_path / "d.csv"
    sample_df.to_csv(path, index=False)
    df = load_marketing_data(path)
    assert "CampaignChannel" in df.columns


def test_load_from_zip_preserves_rows(tmp_path, sample_df):
    import zipfile
    csv_path = tmp_path / "d.csv"
    sample_df.to_csv(csv_path, index=False)
    zip_path = tmp_path / "d.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        z.write(csv_path, arcname="d.csv")
    df = load_marketing_data(zip_path)
    assert df.shape[0] == sample_df.shape[0]


# Extra preprocessing tests

def test_clean_does_not_mutate_original(sample_df):
    original_cols = list(sample_df.columns)
    _ = clean_marketing_data(sample_df)
    assert list(sample_df.columns) == original_cols


def test_prepare_data_test_size_respected(sample_df):
    prepared = prepare_data(sample_df, test_size=0.3, random_state=0)
    ratio = len(prepared.y_test) / (len(prepared.y_train) + len(prepared.y_test))
    assert 0.25 <= ratio <= 0.35


def test_prepare_data_preprocessor_is_fitted(sample_df):
    prepared = prepare_data(sample_df)
    # fitted preprocessors have named transformers_
    assert hasattr(prepared.preprocessor, "transformers_")


# Extra report/recommendation tests

def test_compute_report_has_avg_ad_spend(sample_df):
    report = compute_marketing_report(sample_df)
    assert "avg_ad_spend" in report


def test_compute_report_efficiency_index_present(sample_df):
    report = compute_marketing_report(sample_df)
    # no ROI column so efficiency_index should appear
    assert "efficiency_index" in report


def test_recommendations_include_channel_action(sample_df):
    report = compute_marketing_report(sample_df)
    recs = recommend_content(report, sample_df)
    assert any("canal" in r["title"].lower() or "canal" in r["action"].lower() for r in recs)


def test_recommendations_when_email_click_rate_low(sample_df):
    df = sample_df.copy()
    df["EmailOpens"] = 10
    df["EmailClicks"] = 0
    report = compute_marketing_report(df)
    recs = recommend_content(report, df)
    assert any("email" in r["title"].lower() for r in recs)


def test_summary_empty_missing_values_key_for_clean_df(sample_df):
    summary = get_dataset_summary(sample_df)
    assert isinstance(summary["missing_values"], dict)
