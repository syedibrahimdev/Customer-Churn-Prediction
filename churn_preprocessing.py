"""Single source of truth for turning raw Telco customer records into model features.

Both the training notebooks and the FastAPI service import this module, so the
model is guaranteed to see identically encoded features at training and serving
time. Previously each side had its own copy of the encoding and they had drifted
apart (train/serve skew): three binary columns were inverted at inference.

Encoding rules are explicit (no dependence on which value happens to appear
first in a dataset) and the one-hot categories are fixed, so a single API row
produces exactly the same columns as the full training frame.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "Churn"
ID_COLUMN = "customerID"

# 1 = the "positive"/named value, 0 = the other. Explicit on purpose.
BINARY_MAPS: dict[str, dict[str, int]] = {
    "gender": {"Male": 1, "Female": 0},
    "Partner": {"Yes": 1, "No": 0},
    "Dependents": {"Yes": 1, "No": 0},
    "PhoneService": {"Yes": 1, "No": 0},
    "PaperlessBilling": {"Yes": 1, "No": 0},
}

_SERVICE = ["No", "No internet service", "Yes"]

# The first category of each list is the dropped baseline (drop_first=True).
# Order matches the alphabetical order pandas used for the original model, so
# feature names are unchanged.
MULTI_CATEGORIES: dict[str, list[str]] = {
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": _SERVICE,
    "OnlineBackup": _SERVICE,
    "DeviceProtection": _SERVICE,
    "TechSupport": _SERVICE,
    "StreamingTV": _SERVICE,
    "StreamingMovies": _SERVICE,
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}

TENURE_BINS = [0, 12, 24, 48, 60, np.inf]
TENURE_LABELS = ["0-1yr", "1-2yr", "2-4yr", "4-5yr", "5yr+"]

ADDON_SERVICES = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

RAW_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    *MULTI_CATEGORIES,
    "PaperlessBilling",
    "MonthlyCharges",
    "TotalCharges",
]


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Encode raw Telco records (one row or many) into model features.

    Accepts the raw dataset columns; ``customerID`` and ``Churn`` are ignored if
    present. Raises ``ValueError`` on missing columns or unknown category values
    instead of silently encoding them as zeros.
    """
    missing = [c for c in RAW_FEATURES if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing raw columns: {missing}")

    df = raw[RAW_FEATURES].copy()

    # The raw CSV has blank TotalCharges for brand-new customers (tenure 0).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    # Engineered features. Note: tenure 0 falls outside the first bin and gets
    # no tenure_group dummy; kept as-is to preserve the trained model's behavior.
    df["tenure_group"] = pd.cut(df["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS)
    df["num_addon_services"] = sum((df[c] == "Yes").astype(int) for c in ADDON_SERVICES)
    df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

    for col, mapping in BINARY_MAPS.items():
        encoded = df[col].map(mapping)
        if encoded.isna().any():
            bad = sorted(df.loc[encoded.isna(), col].astype(str).unique())
            raise ValueError(f"Unknown values for {col}: {bad}")
        df[col] = encoded.astype(int)

    for col, categories in MULTI_CATEGORIES.items():
        unknown = set(df[col].dropna().unique()) - set(categories)
        if unknown:
            raise ValueError(f"Unknown values for {col}: {sorted(unknown)}")
        df[col] = pd.Categorical(df[col], categories=categories)

    one_hot_cols = [*MULTI_CATEGORIES, "tenure_group"]
    return pd.get_dummies(df, columns=one_hot_cols, drop_first=True, dtype=int)


def align_to(features: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Order columns as the model expects, failing loudly on any mismatch.

    A silent ``reindex(..., fill_value=0)`` is what let encoding drift go
    unnoticed before, so a mismatch here is treated as a bug, not filled in.
    """
    extra = set(features.columns) - set(feature_columns)
    absent = set(feature_columns) - set(features.columns)
    if extra or absent:
        raise ValueError(f"Feature mismatch. Unexpected: {sorted(extra)}; missing: {sorted(absent)}")
    return features[feature_columns]
