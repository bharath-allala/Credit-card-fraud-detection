"""
Streamlit app for the Credit Card Fraud Detection model.

Loads the artifacts produced by notebooks/fraud_detection_pipeline.ipynb:
- models/model.pkl
- models/scaler.pkl
- models/metadata.json

Run locally with:
    streamlit run app.py

Deploy on Streamlit Community Cloud by pointing it at this file in your GitHub repo.
"""
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="💳", layout="wide")

MODEL_PATH = "models/model.pkl"
SCALER_PATH = "models/scaler.pkl"
METADATA_PATH = "models/metadata.json"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    with open(METADATA_PATH) as f:
        metadata = json.load(f)
    return model, scaler, metadata


def score_dataframe(df: pd.DataFrame, model, scaler, metadata: dict) -> pd.DataFrame:
    feature_columns = metadata["feature_columns"]
    scaled_columns = metadata["scaled_columns"]
    threshold = metadata["threshold"]

    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    X = df[feature_columns].copy()
    X[scaled_columns] = scaler.transform(X[scaled_columns])

    proba = model.predict_proba(X)[:, 1]
    prediction = (proba >= threshold).astype(int)

    out = df.copy()
    out["fraud_probability"] = proba
    out["prediction"] = np.where(prediction == 1, "FRAUD", "legit")
    return out


st.title("💳 Credit Card Fraud Detector")
st.caption(
    "Random Forest model trained on anonymized (PCA-transformed) transaction data. "
    "Predicts the probability that a transaction is fraudulent."
)

try:
    model, scaler, metadata = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model artifacts not found. Run `notebooks/fraud_detection_pipeline.ipynb` first "
        "to generate `models/model.pkl`, `models/scaler.pkl`, and `models/metadata.json`."
    )
    st.stop()

with st.sidebar:
    st.header("Model info")
    st.write(f"**Model:** {metadata['model_name']}")
    st.write(f"**Decision threshold:** {metadata['threshold']:.3f}")
    if metadata.get("test_pr_auc"):
        st.write(f"**Test PR-AUC:** {metadata['test_pr_auc']:.3f}")
    st.divider()
    threshold_override = st.slider(
        "Override decision threshold",
        min_value=0.0, max_value=1.0,
        value=float(metadata["threshold"]), step=0.01,
        help="Raise this to reduce false alarms (higher precision); lower it to catch more fraud (higher recall)."
    )

tab1, tab2 = st.tabs(["📤 Score a CSV of transactions", "✍️ Score a single transaction"])

with tab1:
    st.subheader("Upload transactions")
    st.write(
        "CSV must contain columns: `Time`, `V1`...`V28`, `Amount` "
        "(the same schema as the training data)."
    )
    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded is not None:
        input_df = pd.read_csv(uploaded)
        metadata_local = dict(metadata)
        metadata_local["threshold"] = threshold_override
        try:
            scored = score_dataframe(input_df, model, scaler, metadata_local)
            n_fraud = (scored["prediction"] == "FRAUD").sum()
            st.success(f"Scored {len(scored):,} transactions — flagged {n_fraud:,} as fraud.")
            st.dataframe(
                scored.sort_values("fraud_probability", ascending=False),
                use_container_width=True,
            )
            st.download_button(
                "Download scored results as CSV",
                scored.to_csv(index=False).encode("utf-8"),
                file_name="scored_transactions.csv",
                mime="text/csv",
            )
        except ValueError as e:
            st.error(str(e))

with tab2:
    st.subheader("Manually enter a transaction")
    st.write("Useful for quick experimentation with individual feature values.")

    col1, col2 = st.columns(2)
    with col1:
        time_val = st.number_input("Time (seconds since first transaction)", value=50000.0, step=1000.0)
        amount_val = st.number_input("Amount ($)", value=50.0, step=1.0, min_value=0.0)

    with col2:
        st.write("PCA components (V1–V28) — defaults are dataset means; adjust as needed.")
        preset = st.selectbox("Quick preset", ["Custom / manual entry", "Typical legit example", "Typical fraud-like example"])

    v_values = {}
    default_legit = {f"V{i}": 0.0 for i in range(1, 29)}
    default_fraud_like = {
        "V17": -6.0, "V14": -6.0, "V12": -5.0, "V10": -4.5, "V3": -4.0
    }

    with st.expander("Show / edit all V1–V28 values", expanded=(preset == "Custom / manual entry")):
        cols = st.columns(4)
        for i in range(1, 29):
            key = f"V{i}"
            default_val = default_legit[key]
            if preset == "Typical fraud-like example" and key in default_fraud_like:
                default_val = default_fraud_like[key]
            with cols[(i - 1) % 4]:
                v_values[key] = st.number_input(key, value=float(default_val), key=f"input_{key}")

    if st.button("Score this transaction", type="primary"):
        row = {"Time": time_val, "Amount": amount_val, **v_values}
        single_df = pd.DataFrame([row])
        metadata_local = dict(metadata)
        metadata_local["threshold"] = threshold_override
        scored = score_dataframe(single_df, model, scaler, metadata_local)

        prob = scored.loc[0, "fraud_probability"]
        pred = scored.loc[0, "prediction"]

        if pred == "FRAUD":
            st.error(f"🚨 Predicted: **FRAUD** (probability: {prob:.2%})")
        else:
            st.success(f"✅ Predicted: **legit** (fraud probability: {prob:.2%})")
        st.progress(min(float(prob), 1.0))

st.divider()
st.caption(
    "Built from the fraud_detection_pipeline.ipynb notebook. "
    "Metrics are computed on a PCA-anonymized dataset; real deployments need ongoing "
    "monitoring for data drift and periodic retraining."
)
