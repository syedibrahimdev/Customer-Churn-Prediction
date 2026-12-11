<div align="center">

# 📉 Customer Churn Prediction

**End-to-end ML system predicting telecom customer churn — XGBoost model, SHAP explainability, served via FastAPI, with a Streamlit dashboard frontend.**

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-337AB7?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

[📂 Source Code](https://github.com/syedibrahimdev/customer-churn-prediction)

</div>

---

## 🧐 The Problem

Acquiring a new customer costs far more than retaining an existing one — yet most companies only realize a customer is unhappy after they've already cancelled. This project predicts which customers are at risk of churning before they leave, and explains exactly why, so retention teams can act with specific, targeted interventions instead of generic discounts blasted to everyone.

---

## 🏗️ Architecture

This project uses a two-service architecture, mirroring how ML systems are actually deployed in production — not a single script that does everything.

1. **FastAPI Backend** (`api/main.py`) — loads the trained model once at startup, accepts raw customer data, encodes it with the same `churn_preprocessing.py` module the training notebooks use, and returns a churn probability + SHAP-based explanation
2. **Streamlit Dashboard** (`app.py`) — a separate frontend that sends HTTP requests to the API and renders the results — it never touches the model directly

**Data flow:** `Streamlit form` → `HTTP POST /predict` → `FastAPI (preprocessing → model.predict_proba → SHAP)` → `JSON response` → `Streamlit renders chart`

---

## 📊 Model Performance

| Model | ROC-AUC | F1 (Churn class) | Recall (Churn class) |
|-------|---------|-------------------|----------------------|
| Logistic Regression (baseline) | 0.842 | 0.615 | 0.79 |
| Random Forest (baseline) | 0.825 | 0.546 | 0.49 |
| **XGBoost (tuned)** | **0.845** | **0.625** | **0.82** |

All figures are on the same stratified test set (1,409 customers, 374 churners), threshold 0.5.

Class imbalance (73.5% No Churn / 26.5% Churn) was handled via XGBoost's `scale_pos_weight` (2.769), not SMOTE — this avoids generating synthetic data and keeps the model's probability calibration closer to the real distribution.

Logistic Regression is a strong baseline here (within 0.003 ROC-AUC). XGBoost was kept because it catches more churners (recall 0.82) at a higher F1, and its tree structure gives exact, fast SHAP explanations per prediction.

Hyperparameter tuning via `RandomizedSearchCV` (20 candidates × 5 folds) confirmed no overfitting: CV ROC-AUC (0.848) and test ROC-AUC (0.845) are nearly identical.

### Lift: what a retention team actually gets

A retention budget covers only part of the customer base, so the useful question is how concentrated churners are at the top of the risk ranking:

| Top % of customers by predicted risk | Churn rate in group | Share of all churners captured | Lift vs. random |
|---|---|---|---|
| 10% | 74.3% | 27.8% | 2.80× |
| 20% | 65.5% | 49.2% | 2.47× |
| 30% | 57.8% | 65.2% | 2.18× |

Contacting the riskiest 20% of customers reaches about half of everyone who would churn.

### Train/serve consistency

Feature engineering and encoding live in one module, `churn_preprocessing.py`, imported by both the training notebook and the API. An earlier version kept two copies that had drifted apart: the notebook encoded `gender`, `Dependents` and `PhoneService` as 1 for whichever value appeared first in the CSV, while the API used `Male`/`Yes` = 1, so those three features reached the model inverted and changed the predicted class for 2.1% of test customers. The shared module uses explicit mappings and fixed category lists, fails loudly on unknown values or column mismatches, and `tests/test_api.py` asserts that the API returns exactly the offline model's prediction for real customers.

---

## 🔍 SHAP Explainability

![SHAP Summary Plot](reports/shap_summary.png)

Confirmed top churn drivers, verified against actual SHAP output:

- **Contract type** is the single strongest predictor — two-year contracts strongly reduce churn risk, month-to-month strongly increases it
- **Low tenure** is the second strongest signal — newer customers churn far more often
- **Fiber optic internet** correlates with higher churn risk than DSL or no internet
- **Electronic check payment** increases risk relative to automatic payment methods
- **Missing OnlineSecurity/TechSupport** add-ons correlates with higher churn — these services act as "stickiness" features

**Individual prediction example:**

![SHAP Waterfall Example](reports/shap_waterfall_example.png)

This example shows a customer flagged at 84% churn risk (low tenure, fiber optic, no long-term contract) who ultimately did **not** churn — their TechSupport subscription and payment method partially offset the risk. This illustrates SHAP's real value: understanding *which factors are pulling in each direction*, not just a single probability score.

---

## 📁 Project Structure

```
customer-churn-prediction/
│
├── data/
│   ├── raw/                          # Original Telco Customer Churn dataset
│   └── processed/                    # Train/test splits, fully encoded
│
├── notebooks/
│   ├── 01_EDA.ipynb                  # Exploratory analysis, churn patterns
│   ├── 02_preprocessing.ipynb        # Feature engineering, encoding, split
│   ├── 03_modeling.ipynb             # Baselines, XGBoost, tuning, comparison
│   └── 04_shap_analysis.ipynb        # SHAP global + individual explanations
│
├── models/
│   ├── churn_model.pkl               # Final tuned XGBoost model
│   └── feature_columns.pkl           # Exact column order for inference
│
├── api/
│   └── main.py                       # FastAPI backend endpoint
│
├── churn_preprocessing.py            # Shared feature encoding (training + API)
├── tests/                            # Preprocessing and API consistency tests
│
├── reports/                          # Saved charts from notebooks
│
├── app.py                            # Streamlit dashboard (calls the API)
├── requirements.txt                  # Streamlit + client dependencies
├── api/requirements-api.txt          # FastAPI service dependencies
├── requirements-dev.txt              # API dependencies + pytest
└── README.md
```

---

## 🚀 Getting Started (Local)

```bash
git clone https://github.com/syedibrahimdev/customer-churn-prediction.git
cd customer-churn-prediction
```

> ⚠️ **Note:** the API and dashboard use separate virtual environments due to a dependency conflict between the Streamlit and FastAPI versions used in this project (both depend on incompatible `starlette` versions). Two `venv`s avoid this — a normal pattern for real production systems, where the API and frontend also run as independent services.

**Setup — API environment:**
```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r api/requirements-api.txt
```

**Setup — Dashboard environment:**
```bash
python -m venv venv-streamlit
# Windows:
.\venv-streamlit\Scripts\activate
# macOS/Linux:
source venv-streamlit/bin/activate

pip install -r requirements.txt
```

**Run — Terminal 1 (API, using `venv`, from the repository root):**
```bash
uvicorn api.main:app --reload --port 8000
```
Visit `http://localhost:8000/docs` to test it directly.

**Run — Terminal 2 (Dashboard, using `venv-streamlit`):**
```bash
streamlit run app.py
```
Visit `http://localhost:8501`.

**Tests (API environment):**
```bash
pip install -r requirements-dev.txt
pytest
```

---

## 📊 Dataset

- **Source:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customers, 21 raw features (expanded to 36 after encoding)
- **Target:** `Churn` (Yes/No) — 26.5% positive class

---

## 🔧 Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.9+ |
| Modeling | XGBoost, Scikit-Learn |
| Explainability | SHAP |
| API | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit |

---

## 🗺️ Roadmap

- [x] EDA and feature engineering
- [x] Baseline + XGBoost model comparison with imbalance handling
- [x] SHAP explainability (global + individual)
- [x] FastAPI backend with Pydantic validation
- [x] Streamlit dashboard calling the API
- [x] Shared preprocessing module + train/serve consistency tests
- [ ] Deploy API (Render) + Dashboard (Streamlit Cloud)
- [ ] Batch prediction endpoint (CSV upload)
- [ ] Model monitoring / drift detection over time

---

## 🤝 Contributing

Pull requests are welcome. For major changes, open an issue first to discuss what you'd like to change.

---

## 👨‍💻 Author

**Syed Ibrahim Ahmed**
[![GitHub](https://img.shields.io/badge/GitHub-syedibrahimdev-181717?style=flat&logo=github)](https://github.com/syedibrahimdev)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0077B5?style=flat&logo=linkedin)](linkedin.com/in/syed-ibrahim-ahmed/)

---

<div align="center">
  <sub>Built to show that knowing why a customer might leave matters as much as knowing if they will</sub>
</div>
