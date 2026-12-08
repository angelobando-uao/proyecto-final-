from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_DROP_COLUMNS = ["CustomerID", "AdvertisingPlatform", "AdvertisingTool"]
DEFAULT_TARGET = "Conversion"


@dataclass
class PreparedData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    preprocessor: ColumnTransformer
    X_train_proc: np.ndarray
    X_test_proc: np.ndarray


def clean_marketing_data(
    df: pd.DataFrame,
    target: str = DEFAULT_TARGET,
    drop_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found")
    drop_cols = drop_columns if drop_columns is not None else DEFAULT_DROP_COLUMNS
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()
    existing_drop = [c for c in drop_cols if c in cleaned.columns]
    if existing_drop:
        cleaned = cleaned.drop(columns=existing_drop)
    # Coerce target to numeric binary
    cleaned[target] = pd.to_numeric(cleaned[target], errors="coerce")
    cleaned = cleaned.dropna(subset=[target])
    cleaned[target] = cleaned[target].astype(int)
    # Basic sanity filters
    for col in ["Age", "Income", "AdSpend", "TimeOnSite", "WebsiteVisits"]:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            cleaned = cleaned[cleaned[col].notna()]
            cleaned = cleaned[cleaned[col] >= 0]
    # Clip rates to [0,1] when present
    for col in ["ClickThroughRate", "ConversionRate"]:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            cleaned[col] = cleaned[col].clip(lower=0, upper=1)
    cleaned = cleaned.reset_index(drop=True)
    if cleaned.empty:
        raise ValueError("Dataset is empty after cleaning")
    return cleaned


def split_features_target(df: pd.DataFrame, target: str = DEFAULT_TARGET) -> Tuple[pd.DataFrame, pd.Series]:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found")
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    names = preprocessor.get_feature_names_out()
    return [str(n) for n in names]


def prepare_data(
    df: pd.DataFrame,
    target: str = DEFAULT_TARGET,
    test_size: float = 0.2,
    random_state: int = 42,
    drop_columns: Optional[List[str]] = None,
) -> PreparedData:
    cleaned = clean_marketing_data(df, target=target, drop_columns=drop_columns)
    X, y = split_features_target(cleaned, target=target)
    stratify = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    preprocessor = build_preprocessor(X_train)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    feature_names = get_feature_names(preprocessor)
    return PreparedData(
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.to_numpy().astype(int),
        y_test=y_test.to_numpy().astype(int),
        feature_names=feature_names,
        preprocessor=preprocessor,
        X_train_proc=np.asarray(X_train_proc),
        X_test_proc=np.asarray(X_test_proc),
    )


def transform_new_data(preprocessor: ColumnTransformer, df: pd.DataFrame) -> np.ndarray:
    return np.asarray(preprocessor.transform(df))
