import streamlit as st
import pandas as pd
import numpy as np
import pickle
import mlflow
import mlflow.sklearn
import os

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML Model Deployment",
    page_icon="🚀",
    layout="wide"
)

# ─── Header ───────────────────────────────────────────────────────────────────
st.title("🚀 ML Application Deployment")
st.markdown("**End-to-end MLOps Demo** | Streamlit + MLFlow + DVC + AWS")
st.markdown("---")

# ─── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Configuration")
model_path = st.sidebar.text_input("Model Path", "models/model.pkl")
st.sidebar.markdown("---")
st.sidebar.markdown("**Stack:**")
st.sidebar.markdown("- 🔵 Streamlit UI")
st.sidebar.markdown("- 🟠 MLFlow Tracking")
st.sidebar.markdown("- 🟣 DVC Versioning")
st.sidebar.markdown("- 🟡 AWS Deployment")

# ─── Load Model ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None

model = load_model(model_path)

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🎯 Predict", "📊 Metrics", "📈 MLFlow Runs"])

with tab1:
    st.header("Make Predictions")
    if model is None:
        st.warning("⚠️ No model found. Run the training pipeline first: `dvc repro`")
        st.code("dvc repro", language="bash")
    else:
        st.success("✅ Model loaded successfully!")
        
        col1, col2 = st.columns(2)
        with col1:
            pclass = st.selectbox("Passenger Class", [1, 2, 3])
            age = st.slider("Age", 1, 80, 30)
            sibsp = st.number_input("Siblings/Spouses", 0, 8, 0)
        with col2:
            parch = st.number_input("Parents/Children", 0, 6, 0)
            fare = st.number_input("Fare", 0.0, 600.0, 32.0)
            sex_male = st.selectbox("Sex", ["Female", "Male"]) == "Male"
            embarked_q = st.selectbox("Embarked", ["S", "Q", "C"]) == "Q"
            embarked_s = True  # default

        if st.button("🚀 Predict Survival", type="primary"):
            features = np.array([[pclass, age, sibsp, parch, fare,
                                   int(sex_male), int(embarked_q), int(embarked_s)]])
            try:
                pred = model.predict(features)[0]
                prob = model.predict_proba(features)[0]
                if pred == 1:
                    st.success(f"✅ Survived! Probability: {prob[1]:.2%}")
                else:
                    st.error(f"❌ Did not survive. Probability: {prob[0]:.2%}")
            except Exception as e:
                st.error(f"Prediction error: {e}")

with tab2:
    st.header("Model Metrics")
    if os.path.exists("metrics.json"):
        import json
        with open("metrics.json") as f:
            metrics = json.load(f)
        col1, col2 = st.columns(2)
        col1.metric("Test Accuracy", f"{metrics.get('accuracy', 0):.2%}")
        col2.metric("F1 Score", f"{metrics.get('f1_score', 0):.4f}")
    else:
        st.info("Run `dvc repro` to generate metrics.")

with tab3:
    st.header("MLFlow Experiment Runs")
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    st.markdown(f"MLFlow UI: [{mlflow_uri}]({mlflow_uri})")
    st.code("mlflow ui", language="bash")
    st.info("Start MLFlow server locally to view experiment runs.")
