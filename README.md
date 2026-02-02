# Heart Disease Prediction (Logistic Regression + XGBoost) with MLflow + Streamlit (HIPAA-minded)

A production-style ML project that predicts likelihood of heart disease from structured clinical features.
Includes: data pipeline, model training (LogReg + XGBoost), calibration, subgroup evaluation, explainability,
MLflow experiment tracking, and a Streamlit UI for real-time prediction.

> ⚠️ HIPAA Note:
This project is designed to be "HIPAA-minded" (safe logging, no PHI persistence, minimal data retention).
It does NOT automatically make your deployment HIPAA compliant — that requires organizational controls,
BAAs, infrastructure policies, access control, audit trails, and security procedures.

## Key Features
- Models: Logistic Regression + XGBoost
- Evaluation: ROC-AUC, PR-AUC, F1, sensitivity/specificity, calibration (Brier)
- Subgroup metrics (sex, age bins) for sanity checks
- Explainability: coefficients + SHAP
- MLflow tracking + Streamlit app
- CI + Docker + tests

## Dataset
Put your CSV at: `data/raw/heart.csv`

Expected columns (typical UCI/Kaggle version):
`age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target`

If yours differs: edit `configs/schema.yaml` and `configs/config.yaml`.

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate  # windows: .venv\Scripts\activate
pip install -r requirements.txt

# add data
mkdir -p data/raw
# copy your file to data/raw/heart.csv

python scripts/run_training.py --config configs/config.yaml
mlflow ui --backend-store-uri ./mlruns
streamlit run app/streamlit_app.py
```

## Makefile
```bash
make install
make test
make train
make app
```

## License
MIT
