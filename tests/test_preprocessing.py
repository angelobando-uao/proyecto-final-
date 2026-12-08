import numpy as np
import pandas as pd
import pytest
from src.preprocessing.cleaner import (
    DEFAULT_TARGET,
    build_preprocessor,
    clean_marketing_data,
    get_feature_names,
    prepare_data,
    split_features_target,
    transform_new_data,
)


def test_clean_returns_dataframe(sample_df):
    out = clean_marketing_data(sample_df)
    assert isinstance(out, pd.DataFrame)


def test_clean_drops_duplicates(sample_df):
    df = pd.concat([sample_df, sample_df.iloc[[0]]], ignore_index=True)
    out = clean_marketing_data(df)
    assert len(out) == len(sample_df)


def test_clean_drops_customer_id(sample_df):
    out = clean_marketing_data(sample_df)
    assert "CustomerID" not in out.columns


def test_clean_drops_advertising_columns(sample_df):
    out = clean_marketing_data(sample_df)
    assert "AdvertisingPlatform" not in out.columns
    assert "AdvertisingTool" not in out.columns


def test_clean_keeps_target(sample_df):
    out = clean_marketing_data(sample_df)
    assert DEFAULT_TARGET in out.columns


def test_clean_target_is_int(sample_df):
    out = clean_marketing_data(sample_df)
    assert str(out[DEFAULT_TARGET].dtype) in ("int64", "int32", "int8")


def test_clean_removes_negative_age(sample_df):
    df = sample_df.copy()
    df.loc[0, "Age"] = -5
    out = clean_marketing_data(df)
    assert (out["Age"] >= 0).all()


def test_clean_removes_negative_income(sample_df):
    df = sample_df.copy()
    df.loc[0, "Income"] = -100
    out = clean_marketing_data(df)
    assert (out["Income"] >= 0).all()


def test_clean_clips_ctr(sample_df):
    df = sample_df.copy()
    df.loc[0, "ClickThroughRate"] = 1.5
    out = clean_marketing_data(df)
    assert out["ClickThroughRate"].max() <= 1.0


def test_clean_clips_conversion_rate(sample_df):
    df = sample_df.copy()
    df.loc[0, "ConversionRate"] = 2.0
    out = clean_marketing_data(df)
    assert out["ConversionRate"].max() <= 1.0


def test_clean_raises_missing_target(sample_df):
    with pytest.raises(ValueError):
        clean_marketing_data(sample_df.drop(columns=["Conversion"]))


def test_clean_raises_empty_after_filter():
    df = pd.DataFrame(
        {
            "Age": [-1, -2],
            "Gender": ["M", "F"],
            "Income": [100, 200],
            "CampaignChannel": ["Email", "SEO"],
            "CampaignType": ["A", "B"],
            "AdSpend": [1.0, 2.0],
            "ClickThroughRate": [0.1, 0.2],
            "ConversionRate": [0.1, 0.2],
            "WebsiteVisits": [1, 2],
            "PagesPerVisit": [1.0, 2.0],
            "TimeOnSite": [1.0, 2.0],
            "SocialShares": [1, 2],
            "EmailOpens": [1, 2],
            "EmailClicks": [1, 2],
            "PreviousPurchases": [1, 2],
            "LoyaltyPoints": [1, 2],
            "Conversion": [1, 0],
        }
    )
    with pytest.raises(ValueError):
        clean_marketing_data(df)


def test_clean_custom_drop_columns(sample_df):
    out = clean_marketing_data(sample_df, drop_columns=["CustomerID"])
    assert "CustomerID" not in out.columns
    # AdvertisingPlatform should remain since we overrode drop list
    assert "AdvertisingPlatform" in out.columns


def test_clean_no_rows_lost_on_valid_data(sample_df):
    out = clean_marketing_data(sample_df)
    assert len(out) == len(sample_df.drop_duplicates())


def test_split_features_target_shapes(sample_df):
    cleaned = clean_marketing_data(sample_df)
    X, y = split_features_target(cleaned)
    assert len(X) == len(y)
    assert "Conversion" not in X.columns


def test_split_raises_missing_target(sample_df):
    cleaned = clean_marketing_data(sample_df).drop(columns=["Conversion"])
    with pytest.raises(ValueError):
        split_features_target(cleaned)


def test_build_preprocessor_fit_transform(sample_df):
    cleaned = clean_marketing_data(sample_df)
    X, _ = split_features_target(cleaned)
    pre = build_preprocessor(X)
    Xt = pre.fit_transform(X)
    assert Xt.shape[0] == len(X)
    assert Xt.shape[1] > 0


def test_build_preprocessor_handles_cat_and_num(sample_df):
    cleaned = clean_marketing_data(sample_df)
    X, _ = split_features_target(cleaned)
    pre = build_preprocessor(X)
    pre.fit(X)
    names = get_feature_names(pre)
    assert any("Gender" in n for n in names)
    assert any("Age" in n or n == "Age" for n in names)


def test_get_feature_names_returns_list(sample_df):
    cleaned = clean_marketing_data(sample_df)
    X, _ = split_features_target(cleaned)
    pre = build_preprocessor(X)
    pre.fit(X)
    names = get_feature_names(pre)
    assert isinstance(names, list)
    assert all(isinstance(n, str) for n in names)


def test_prepare_data_returns_object(sample_df):
    prepared = prepare_data(sample_df)
    assert prepared.X_train_proc.shape[0] > 0


def test_prepare_data_split_sizes(sample_df):
    prepared = prepare_data(sample_df, test_size=0.25)
    total = len(prepared.y_train) + len(prepared.y_test)
    assert total == len(clean_marketing_data(sample_df))
    expected = int(total * 0.25)
    assert len(prepared.y_test) == expected or abs(len(prepared.y_test) - expected) <= 1


def test_prepare_data_y_is_binary(sample_df):
    prepared = prepare_data(sample_df)
    assert set(np.unique(prepared.y_train)).issubset({0, 1})
    assert set(np.unique(prepared.y_test)).issubset({0, 1})


def test_prepare_data_feature_names_match_shape(sample_df):
    prepared = prepare_data(sample_df)
    assert len(prepared.feature_names) == prepared.X_train_proc.shape[1]


def test_prepare_data_transform_new_data(sample_df):
    prepared = prepare_data(sample_df)
    new = sample_df.drop(columns=["Conversion"]).head(5).copy()
    # ensure it has required columns as raw
    Xt = transform_new_data(prepared.preprocessor, new)
    assert Xt.shape[0] == 5
    assert Xt.shape[1] == prepared.X_train_proc.shape[1]


def test_prepare_data_no_nan_in_output(sample_df):
    prepared = prepare_data(sample_df)
    assert not np.isnan(prepared.X_train_proc).any()
    assert not np.isnan(prepared.X_test_proc).any()


def test_prepare_data_reproducible(sample_df):
    p1 = prepare_data(sample_df, random_state=123)
    p2 = prepare_data(sample_df, random_state=123)
    assert np.array_equal(p1.y_train, p2.y_train)


def test_prepare_data_different_random_state_changes_split(sample_df):
    p1 = prepare_data(sample_df, random_state=1)
    p2 = prepare_data(sample_df, random_state=2)
    # Very unlikely to be identical
    assert not np.array_equal(p1.y_train, p2.y_train)


def test_transform_new_data_preserves_row_count(sample_df):
    prepared = prepare_data(sample_df)
    raw = sample_df.drop(columns=["Conversion"]).head(10)
    Xt = transform_new_data(prepared.preprocessor, raw)
    assert Xt.shape[0] == 10
