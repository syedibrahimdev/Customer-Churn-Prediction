"""Guards against train/serve skew between the notebooks and the API."""

from pathlib import Path

import joblib
import pandas as pd
import pytest

from churn_preprocessing import RAW_FEATURES, align_to, build_features

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
FEATURE_COLUMNS = joblib.load(ROOT / "models" / "feature_columns.pkl")


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return pd.read_csv(RAW_CSV)


def test_features_match_saved_model_columns(raw):
    assert list(build_features(raw).columns) == FEATURE_COLUMNS


def test_binary_encoding_is_explicit():
    row = {c: None for c in RAW_FEATURES}
    row.update(
        gender="Male", SeniorCitizen=0, Partner="No", Dependents="Yes", tenure=5,
        PhoneService="Yes", MultipleLines="No", InternetService="DSL",
        OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No", TechSupport="No",
        StreamingTV="No", StreamingMovies="No", Contract="Month-to-month",
        PaperlessBilling="No", PaymentMethod="Mailed check",
        MonthlyCharges=50.0, TotalCharges=250.0,
    )
    feats = build_features(pd.DataFrame([row])).iloc[0]
    assert feats["gender"] == 1  # Male
    assert feats["Partner"] == 0
    assert feats["Dependents"] == 1  # Yes
    assert feats["PhoneService"] == 1  # Yes
    assert feats["PaperlessBilling"] == 0


def test_single_row_encoding_matches_batch(raw):
    """One-row requests (the API) must encode exactly like the training batch."""
    sample = raw.sample(200, random_state=0)
    batch = build_features(sample)
    for i in range(len(sample)):
        one = align_to(build_features(sample.iloc[[i]]), FEATURE_COLUMNS)
        pd.testing.assert_series_equal(
            one.iloc[0], batch.iloc[i][FEATURE_COLUMNS], check_names=False, check_dtype=False
        )


def test_unknown_category_is_rejected(raw):
    bad = raw.head(1).copy()
    bad["Contract"] = "Three year"
    with pytest.raises(ValueError, match="Contract"):
        build_features(bad)


def test_align_to_fails_loudly_on_mismatch(raw):
    feats = build_features(raw.head(3)).drop(columns=["tenure"])
    with pytest.raises(ValueError, match="tenure"):
        align_to(feats, FEATURE_COLUMNS)
