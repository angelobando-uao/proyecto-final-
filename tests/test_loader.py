import pandas as pd
import pytest
from src.data.loader import (
    REQUIRED_COLUMNS,
    DataLoadError,
    get_dataset_summary,
    load_marketing_data,
    validate_marketing_data,
)


def test_required_columns_contains_target():
    assert "Conversion" in REQUIRED_COLUMNS


def test_required_columns_contains_age():
    assert "Age" in REQUIRED_COLUMNS


def test_required_columns_contains_income():
    assert "Income" in REQUIRED_COLUMNS


def test_required_columns_contains_channel():
    assert "CampaignChannel" in REQUIRED_COLUMNS


def test_required_columns_count():
    assert len(REQUIRED_COLUMNS) == 17


def test_load_csv_success(tmp_path, sample_df):
    path = tmp_path / "data.csv"
    sample_df.to_csv(path, index=False)
    df = load_marketing_data(path)
    assert len(df) == len(sample_df)


def test_load_csv_returns_dataframe(tmp_path, sample_df):
    path = tmp_path / "data.csv"
    sample_df.to_csv(path, index=False)
    df = load_marketing_data(path)
    assert isinstance(df, pd.DataFrame)


def test_load_from_directory(tmp_path, sample_df):
    sample_df.to_csv(tmp_path / "a.csv", index=False)
    df = load_marketing_data(tmp_path)
    assert not df.empty


def test_load_from_zip(tmp_path, sample_df):
    csv_path = tmp_path / "data.csv"
    sample_df.to_csv(csv_path, index=False)
    zip_path = tmp_path / "data.zip"
    import zipfile

    with zipfile.ZipFile(zip_path, "w") as z:
        z.write(csv_path, arcname="data.csv")
    df = load_marketing_data(zip_path)
    assert len(df) == len(sample_df)


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(DataLoadError):
        load_marketing_data(tmp_path / "missing.csv")


def test_load_unsupported_extension_raises(tmp_path):
    p = tmp_path / "data.txt"
    p.write_text("hello", encoding="utf-8")
    with pytest.raises(DataLoadError):
        load_marketing_data(p)


def test_load_empty_csv_raises(tmp_path):
    path = tmp_path / "empty.csv"
    pd.DataFrame(columns=REQUIRED_COLUMNS).to_csv(path, index=False)
    with pytest.raises(DataLoadError):
        load_marketing_data(path)


def test_load_missing_required_column_raises(tmp_path, sample_df):
    bad = sample_df.drop(columns=["Conversion"])
    path = tmp_path / "bad.csv"
    bad.to_csv(path, index=False)
    with pytest.raises(DataLoadError):
        load_marketing_data(path)


def test_load_custom_required_columns(tmp_path, sample_df):
    path = tmp_path / "data.csv"
    sample_df.to_csv(path, index=False)
    df = load_marketing_data(path, required_columns=["Age", "Gender"])
    assert "Age" in df.columns


def test_load_custom_required_columns_missing_raises(tmp_path, sample_df):
    path = tmp_path / "data.csv"
    sample_df.to_csv(path, index=False)
    with pytest.raises(DataLoadError):
        load_marketing_data(path, required_columns=["NotACol"])


def test_load_zip_without_csv_raises(tmp_path):
    import zipfile

    zip_path = tmp_path / "data.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr("readme.txt", "no csv")
    with pytest.raises(DataLoadError):
        load_marketing_data(zip_path)


def test_load_directory_without_csv_raises(tmp_path):
    (tmp_path / "note.txt").write_text("x", encoding="utf-8")
    with pytest.raises(DataLoadError):
        load_marketing_data(tmp_path)


def test_summary_rows(sample_df):
    summary = get_dataset_summary(sample_df)
    assert summary["rows"] == len(sample_df)


def test_summary_columns(sample_df):
    summary = get_dataset_summary(sample_df)
    assert summary["columns"] == sample_df.shape[1]


def test_summary_has_column_names(sample_df):
    summary = get_dataset_summary(sample_df)
    assert "Age" in summary["column_names"]


def test_summary_duplicates_count(sample_df):
    df = pd.concat([sample_df, sample_df.iloc[[0]]], ignore_index=True)
    summary = get_dataset_summary(df)
    assert summary["duplicates"] == 1


def test_summary_target_distribution(sample_df):
    summary = get_dataset_summary(sample_df)
    assert "target_distribution" in summary


def test_summary_missing_values_detected():
    df = pd.DataFrame({"A": [1, None], "B": [2, 3], "Conversion": [1, 0]})
    summary = get_dataset_summary(df)
    assert summary["missing_values"]["A"] == 1


def test_summary_no_target_no_distribution():
    df = pd.DataFrame({"A": [1, 2]})
    summary = get_dataset_summary(df)
    assert "target_distribution" not in summary


def test_validate_ok(sample_df):
    issues = validate_marketing_data(sample_df)
    assert isinstance(issues, list)


def test_validate_empty_df():
    issues = validate_marketing_data(pd.DataFrame())
    assert any("empty" in i for i in issues)


def test_validate_missing_column():
    df = pd.DataFrame({"Age": [1]})
    issues = validate_marketing_data(df)
    assert any("missing column" in i for i in issues)


def test_validate_negative_age():
    df = pd.DataFrame({c: [0] for c in REQUIRED_COLUMNS})
    df.loc[0, "Age"] = -1
    issues = validate_marketing_data(df)
    assert any("Age" in i for i in issues)


def test_validate_negative_income():
    df = pd.DataFrame({c: [0] for c in REQUIRED_COLUMNS})
    df.loc[0, "Income"] = -5
    issues = validate_marketing_data(df)
    assert any("Income" in i for i in issues)


def test_validate_negative_adspend():
    df = pd.DataFrame({c: [0] for c in REQUIRED_COLUMNS})
    df.loc[0, "AdSpend"] = -1
    issues = validate_marketing_data(df)
    assert any("AdSpend" in i for i in issues)


def test_validate_non_binary_conversion():
    df = pd.DataFrame({c: [0] for c in REQUIRED_COLUMNS})
    df.loc[0, "Conversion"] = 2
    issues = validate_marketing_data(df)
    assert any("Conversion" in i for i in issues)


def test_validate_binary_conversion_ok():
    df = pd.DataFrame({c: [0] for c in REQUIRED_COLUMNS})
    df["Conversion"] = [1]
    issues = validate_marketing_data(df)
    assert not any("Conversion must be binary" in i for i in issues)
