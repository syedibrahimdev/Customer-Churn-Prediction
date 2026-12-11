"""The API must return exactly what the offline model predicts for the same customer."""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app, feature_columns, model
from churn_preprocessing import RAW_FEATURES, align_to, build_features

RAW_CSV = Path(__file__).resolve().parent.parent / "data" / "raw" / "Telco-Customer-Churn.csv"

client = TestClient(app)


def _payload(row: pd.Series) -> dict:
    payload = {c: row[c] for c in RAW_FEATURES}
    payload["SeniorCitizen"] = int(row["SeniorCitizen"])
    payload["tenure"] = int(row["tenure"])
    payload["MonthlyCharges"] = float(row["MonthlyCharges"])
    payload["TotalCharges"] = float(row["TotalCharges"])
    return payload


@pytest.fixture(scope="module")
def customers() -> pd.DataFrame:
    raw = pd.read_csv(RAW_CSV)
    raw = raw[raw["tenure"] > 0]  # blank TotalCharges only occurs at tenure 0
    raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"])
    return raw.sample(25, random_state=1)


def test_health():
    assert client.get("/").json()["status"] == "ok"


def test_api_matches_offline_model(customers):
    expected = model.predict_proba(align_to(build_features(customers), feature_columns))[:, 1]
    for (_, row), proba in zip(customers.iterrows(), expected):
        resp = client.post("/predict", json=_payload(row))
        assert resp.status_code == 200
        body = resp.json()
        assert body["churn_probability"] == pytest.approx(round(float(proba), 4), abs=1e-4)
        assert body["will_churn"] == bool(proba >= 0.5)
        assert len(body["top_factors"]) == 5


def test_invalid_input_rejected(customers):
    payload = _payload(customers.iloc[0])
    payload["Contract"] = "Three year"
    assert client.post("/predict", json=payload).status_code == 422
