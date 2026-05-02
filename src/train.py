import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "models", "churn_model.pkl")

np.random.seed(42)

X, y = [], []

for _ in range(1000):
    tenure = np.random.randint(0, 72)
    monthly = np.random.randint(20, 120)
    total = tenure * monthly + np.random.randint(-100, 100)
    contract = np.random.randint(0, 3)

    churn = 1 if (tenure < 12 and monthly > 80) else 0

    X.append([tenure, monthly, total, contract])
    y.append(churn)

model = RandomForestClassifier()
model.fit(X, y)

joblib.dump(model, model_path)

print("✅ Model trained and saved!")