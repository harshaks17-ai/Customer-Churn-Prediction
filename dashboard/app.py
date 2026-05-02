import streamlit as st
import sys
import os
import pandas as pd
import numpy as np
def get_feature_importance_local():
    try:
        import joblib
        import os

        BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        model_path = os.path.join(BASE_DIR, "models", "churn_model.pkl")

        model = joblib.load(model_path)

        features = ["Tenure", "MonthlyCharges", "TotalCharges", "Contract"]
        importance = model.feature_importances_

        return dict(zip(features, importance))
    except:
        return {}
# -------- FIX IMPORT PATH --------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from src.predict import predict_churn

# -------- PAGE CONFIG --------
st.set_page_config(page_title="Churn AI", layout="wide")

# -------- UI STYLE --------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #020617, #0f172a);
    color: #e2e8f0;
}
.title {
    font-size: 42px;
    font-weight: bold;
    background: linear-gradient(90deg,#22c55e,#06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.card {
    background: rgba(255,255,255,0.05);
    padding: 20px;
    border-radius: 16px;
}
.stButton>button {
    background: linear-gradient(90deg,#22c55e,#06b6d4);
    color: white;
}
</style>
""", unsafe_allow_html=True)

# -------- HEADER --------
st.markdown('<div class="title">🚀 Customer Churn Intelligence</div>', unsafe_allow_html=True)
st.write("AI-powered churn prediction + insights dashboard")

# -------- SIDEBAR --------
st.sidebar.header("Customer Input")

tenure = st.sidebar.slider("Tenure", 0, 72, 12)
monthly = st.sidebar.slider("Monthly Charges", 20, 150, 70)
total = st.sidebar.slider("Total Charges", 0, 10000, 2000)
contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

contract_map = {
    "Month-to-month": 0,
    "One year": 1,
    "Two year": 2
}

# -------- ANALYTICS --------
st.subheader("📈 Business Insights")

data = pd.DataFrame({
    "Tenure": np.random.randint(0, 72, 100),
    "Monthly": np.random.randint(20, 120, 100)
})

st.line_chart(data)

# -------- PREDICTION --------
if st.sidebar.button("Predict"):

    result = predict_churn([
        tenure,
        monthly,
        total,
        contract_map[contract]
    ])

    st.subheader("📊 Prediction Result")

    col1, col2, col3 = st.columns(3)
    col1.metric("Churn", result["churn"])
    col2.metric("Probability", f"{result['probability']:.2f}")
    col3.metric("Risk", result["risk"])

    st.progress(result["probability"])

    st.markdown(f"""
    <div class="card">
    <h4>🎯 Recommended Action</h4>
    <p>{result["action"]}</p>
    </div>
    """, unsafe_allow_html=True)

    # -------- FEATURE IMPORTANCE --------
    st.subheader("📊 Feature Importance")

    importance = get_feature_importance_local()

    if importance:
        df_imp = pd.DataFrame({
            "Feature": list(importance.keys()),
            "Importance": list(importance.values())
        })
        st.bar_chart(df_imp.set_index("Feature"))
    else:
        st.warning("Feature importance not available")

    # -------- SAVE PREDICTIONS --------
    row = {
        "tenure": tenure,
        "monthly": monthly,
        "total": total,
        "contract": contract,
        "churn": result["churn"],
        "probability": result["probability"]
    }

    df = pd.DataFrame([row])

    file = "predictions.csv"

    if os.path.exists(file):
        df.to_csv(file, mode='a', header=False, index=False)
    else:
        df.to_csv(file, index=False)

    # -------- STATUS --------
    if result["risk"] == "HIGH":
        st.error("⚠️ High Risk Customer")
    elif result["risk"] == "MEDIUM":
        st.warning("⚡ Medium Risk Customer")
    else:
        st.success("✅ Low Risk Customer")