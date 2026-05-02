import joblib
import numpy as np
import os

# -------- PATH SETUP --------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "models", "churn_model.pkl")

# -------- LOAD MODEL --------
if not os.path.exists(model_path):
    raise FileNotFoundError("❌ Model not found. Run: python src/train.py")

model = joblib.load(model_path)

# -------- PREDICTION FUNCTION --------
def predict_churn(features):
    arr = np.array(features).reshape(1, -1)

    pred = model.predict(arr)[0]
    prob = model.predict_proba(arr)[0][1]

    if prob > 0.75:
        risk = "HIGH"
        action = "Give Discount"
    elif prob > 0.5:
        risk = "MEDIUM"
        action = "Send Offer"
    else:
        risk = "LOW"
        action = "No Action"

    return {
        "churn": int(pred),
        "probability": float(prob),
        "risk": risk,
        "action": action
    }

# -------- FEATURE IMPORTANCE --------
def get_feature_importance():
    try:
        features = ["Tenure", "MonthlyCharges", "TotalCharges", "Contract"]
        importance = model.feature_importances_
        return dict(zip(features, importance))
    except:
        return {}