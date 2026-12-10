"""
Checks that everything is consistent. Run after the notebook and generate_report.py:

    python verify_results.py

1. Reloads house_price_model.pkl, repeats the train/test split (test_size=0.2, random_state=42),
   recomputes MAE, RMSE and R², and compares them with metrics.json (written by the notebook).
2. Reads the PDF report and confirms the same numbers appear in its text.
3. Confirms the report is 2-4 pages and that all deliverable files exist.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from pypdf import PdfReader
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
failures = []


def check(condition, message):
    print(("[PASS] " if condition else "[FAIL] ") + message)
    if not condition:
        failures.append(message)


# 1. recompute the metrics from the saved model
bundle = joblib.load(BASE / "house_price_model.pkl")
metrics = json.loads((BASE / "metrics.json").read_text(encoding="utf-8"))
data = fetch_california_housing(as_frame=True)
X, y = data.data, data.target
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pred = bundle["model"].predict(X_test[bundle["feature_names"]])
recomputed = {"mae": mean_absolute_error(y_test, pred),
              "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
              "r2": r2_score(y_test, pred)}
for key, value in recomputed.items():
    check(abs(value - metrics[key]) < 1e-9, f"{key.upper()} recomputed from saved model = {value:.4f} matches metrics.json ({metrics[key]:.4f})")

# 2. numbers present in the PDF
pdf = PdfReader(str(BASE / "Task1_Linear_Regression_Report.pdf"))
text = " ".join(page.extract_text() for page in pdf.pages)
for key, label in [("mae", "MAE"), ("rmse", "RMSE"), ("r2", "R2")]:
    check(f"{metrics[key]:.4f}" in text, f"Report contains {label} = {metrics[key]:.4f}")
check(2 <= len(pdf.pages) <= 4, f"Report length is {len(pdf.pages)} pages (required: 2-4)")

# 3. files
for name in ["task1_ml_linear_regression.ipynb", "Task1_Linear_Regression_Report.pdf", "Task1_Complete_Assignment.pdf", "house_price_model.pkl",
             "app.py", "requirements.txt", "README.md", "metrics.json"]:
    check((BASE / name).exists(), f"File present: {name}")

print("\nALL CHECKS PASSED" if not failures else f"\n{len(failures)} CHECK(S) FAILED")
sys.exit(1 if failures else 0)
