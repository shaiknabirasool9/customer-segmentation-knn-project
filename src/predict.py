import joblib
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
# Load model
model = joblib.load(MODEL_DIR / "knn_customer_model.pkl")
scaler = joblib.load(MODEL_DIR / "scaler.pkl")
# New customer
customer = pd.DataFrame(
[
[
1,
30,
50000,
75
]
],
columns=[
"Gender",
"Age",
"Annual_Income",
"Spending_Score"])
# Scale
customer = scaler.transform(customer)
# Prediction
result = model.predict(
customer
)
if result[0]==0:
    print("Low Value Customer")
elif result[0]==1:
    print("Medium Value Customer")
else:
    print("High Value Customer")