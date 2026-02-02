import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Prediction", layout="centered")

st.title("🫀 Heart Disease Risk Prediction")
st.caption("Logistic Regression + XGBoost (calibrated) | MLflow-tracked | HIPAA-minded logging (no PHI persistence)")

MODEL_PATH = st.sidebar.selectbox(
    "Choose model",
    [
        "artifacts/models/logreg_calibrated.joblib",
        "artifacts/models/xgb_calibrated.joblib",
    ],
)

@st.cache_resource
def load_model(path: str):
    return joblib.load(path)

model = load_model(MODEL_PATH)

st.subheader("Enter patient features")

age = st.number_input("age", 0, 120, 54)
sex = st.selectbox("sex (0=female, 1=male)", [0, 1], index=1)
cp = st.selectbox("cp (chest pain type)", [0, 1, 2, 3], index=0)
trestbps = st.number_input("trestbps (resting BP)", 50, 250, 130)
chol = st.number_input("chol (cholesterol)", 50, 600, 240)
fbs = st.selectbox("fbs (fasting blood sugar > 120)", [0, 1], index=0)
restecg = st.selectbox("restecg", [0, 1, 2], index=1)
thalach = st.number_input("thalach (max heart rate)", 50, 250, 150)
exang = st.selectbox("exang (exercise induced angina)", [0, 1], index=0)
oldpeak = st.number_input("oldpeak (ST depression)", 0.0, 10.0, 1.0, step=0.1)
slope = st.selectbox("slope", [0, 1, 2], index=1)
ca = st.selectbox("ca (num major vessels)", [0, 1, 2, 3, 4], index=0)
thal = st.selectbox("thal", [0, 1, 2, 3], index=2)

X = pd.DataFrame([{
    "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol, "fbs": fbs,
    "restecg": restecg, "thalach": thalach, "exang": exang, "oldpeak": oldpeak,
    "slope": slope, "ca": ca, "thal": thal
}])

if st.button("Predict risk"):
    prob = float(model.predict_proba(X)[:, 1][0])
    st.metric("Predicted Probability (heart disease)", f"{prob:.3f}")
    threshold = 0.5
    label = "Higher risk" if prob >= threshold else "Lower risk"
    st.write(f"**Decision (@ {threshold:.2f} threshold):** {label}")
    st.info("Educational/demo use only. Clinical decisions require validated workflows and physician oversight.")
