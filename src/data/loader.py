from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd


REQUIRED_COLUMNS = [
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
    "Conversion",
]

OPTIONAL_ID_COLUMNS = ["CustomerID", "AdvertisingPlatform", "AdvertisingTool"]


class DataLoadError(ValueError):
    pass


def _resolve_csv_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_dir():
        csvs = sorted(path.glob("*.csv"))
        if not csvs:
            raise DataLoadError(f"No CSV files found in directory: {path}")
        return csvs[0]
    if path.suffix.lower() == ".zip":
        extract_dir = path.parent / "_extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "r") as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not names:
                raise DataLoadError("Zip file does not contain a CSV")
            zf.extract(names[0], extract_dir)
            return extract_dir / names[0]
    if path.suffix.lower() == ".csv":
        return path
    raise DataLoadError(f"Unsupported file type: {path.suffix}")


def load_marketing_data(
    source: str | Path,
    required_columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    csv_path = _resolve_csv_path(source)
    if not csv_path.exists():
        raise DataLoadError(f"Data file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if df.empty:
        raise DataLoadError("Loaded dataset is empty")
    required = list(required_columns) if required_columns is not None else REQUIRED_COLUMNS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataLoadError(f"Missing required columns: {missing}")
    return df


def get_dataset_summary(df: pd.DataFrame) -> dict:
    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "missing_values": {k: int(v) for k, v in df.isna().sum().to_dict().items() if int(v) > 0},
        "duplicates": int(df.duplicated().sum()),
    }
    if "Conversion" in df.columns:
        conv = df["Conversion"].value_counts(dropna=False).to_dict()
        summary["target_distribution"] = {str(k): int(v) for k, v in conv.items()}
    return summary


def validate_marketing_data(df: pd.DataFrame) -> list[str]:
    issues: list[str] = []
    if df.empty:
        issues.append("dataset is empty")
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            issues.append(f"missing column: {col}")
    if "Age" in df.columns:
        if (pd.to_numeric(df["Age"], errors="coerce") < 0).any():
            issues.append("Age contains negative values")
    if "Income" in df.columns:
        if (pd.to_numeric(df["Income"], errors="coerce") < 0).any():
            issues.append("Income contains negative values")
    for col in ["AdSpend", "ClickThroughRate", "ConversionRate", "TimeOnSite"]:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            if (vals < 0).any():
                issues.append(f"{col} contains negative values")
    if "Conversion" in df.columns:
        allowed = {0, 1}
        vals = set(pd.to_numeric(df["Conversion"], errors="coerce").dropna().unique().tolist())
        if not vals.issubset(allowed):
            issues.append("Conversion must be binary (0/1)")
    return issues
