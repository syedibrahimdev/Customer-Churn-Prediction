from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from churn_preprocessing import align_to, build_features

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts customer churn probability with SHAP explainability",
    version="1.0.0",
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "churn_model.pkl"
FEATURES_PATH = MODELS_DIR / "feature_columns.pkl"

model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURES_PATH)
explainer = shap.TreeExplainer(model)


# Request schema: matches the RAW Telco dataset columns, before encoding
class CustomerInput(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=100)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


class PredictionResponse(BaseModel):
    churn_probability: float
    will_churn: bool
    top_factors: list[dict]


def preprocess_input(customer: CustomerInput) -> pd.DataFrame:
    """Encode one request with the same code the model was trained with."""
    raw = pd.DataFrame([customer.model_dump()])
    return align_to(build_features(raw), feature_columns)


@app.get("/")
def root():
    return {"status": "ok", "message": "Customer Churn Prediction API is running"}


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerInput):
    try:
        processed = preprocess_input(customer)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Preprocessing error: {str(e)}")

    proba = model.predict_proba(processed)[0][1]
    will_churn = bool(proba >= 0.5)

    # SHAP explanation for this specific prediction
    shap_values = explainer.shap_values(processed)
    feature_impact = list(zip(feature_columns, shap_values[0]))
    feature_impact.sort(key=lambda x: abs(x[1]), reverse=True)

    top_factors = [
        {"feature": name, "impact": round(float(value), 4)}
        for name, value in feature_impact[:5]
    ]

    return PredictionResponse(
        churn_probability=round(float(proba), 4),
        will_churn=will_churn,
        top_factors=top_factors,
    )