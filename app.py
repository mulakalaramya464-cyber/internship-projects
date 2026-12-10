"""
Streamlit app: California house value predictor (uses the saved Linear Regression model).

Run:   streamlit run app.py
Needs: house_price_model.pkl and metrics.json (both are created by running the notebook).
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_FILE = BASE / "house_price_model.pkl"
METRICS_FILE = BASE / "metrics.json"
PRICE_UNIT = 100_000   # the model predicts in units of $100,000

FEATURE_HELP = {
    "MedInc": "Median household income of the area (in tens of thousands of USD, e.g. 5.0 = $50,000)",
    "HouseAge": "Median age of the houses in the area (years)",
    "AveRooms": "Average number of rooms per household",
    "AveBedrms": "Average number of bedrooms per household",
    "Population": "Number of people living in the area",
    "AveOccup": "Average number of people per household",
    "Latitude": "Latitude of the area (north-south position)",
    "Longitude": "Longitude of the area (east-west position)",
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


def load_metrics():
    if METRICS_FILE.exists():
        with open(METRICS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def predict_price(bundle, values):
    """Return the predicted median house value in USD for one set of feature values."""
    row = pd.DataFrame([values])[bundle["feature_names"]]     # keep the training column order
    return float(bundle["model"].predict(row)[0]) * PRICE_UNIT


def main():
    st.set_page_config(page_title="California House Price Predictor", page_icon="🏠", layout="centered")
    st.title("🏠 California House Price Predictor")
    st.caption("Linear Regression model trained on the California Housing dataset (1990 census). "
               "Maincrafts Technology: AI & ML Internship, Task 1.")

    if not MODEL_FILE.exists():
        st.error("house_price_model.pkl was not found. Run the notebook first (see README.md).")
        st.stop()

    bundle = load_model()
    metrics = load_metrics()
    stats = metrics.get("feature_stats", {})

    st.subheader("Enter the details of the neighbourhood")
    values, outside_typical = {}, []
    columns = st.columns(2)
    for index, name in enumerate(bundle["feature_names"]):
        s = stats.get(name)
        with columns[index % 2]:
            if s:
                values[name] = st.number_input(
                    name, min_value=float(s["min"]), max_value=float(s["max"]), value=float(s["median"]),
                    help=f"{FEATURE_HELP.get(name, '')}. Typical range in the data: "
                         f"{s['q01']:.2f} to {s['q99']:.2f}.")
                if not (s["q01"] <= values[name] <= s["q99"]):
                    outside_typical.append(name)
            else:   # fallback if metrics.json is missing
                values[name] = st.number_input(name, value=0.0, help=FEATURE_HELP.get(name, ""))

    if st.button("Predict house value", type="primary"):
        price = predict_price(bundle, values)
        st.success("Prediction complete")
        st.metric("Predicted median house value", f"${price:,.0f}")
        if price <= 0:
            st.warning("The model produced a value at or below zero. The inputs are probably unrealistic "
                       "(a plain linear model can do this).")
        if outside_typical:
            st.warning("These inputs are outside the typical range of the training data, so the prediction is less "
                       f"reliable: {', '.join(outside_typical)}.")
        if "mae" in metrics:
            st.info(f"On the test set this model's average error was about ${metrics['mae'] * PRICE_UNIT:,.0f} "
                    f"(R² = {metrics['r2']:.2f}). Treat the result as an estimate, not a valuation.")
        st.map(pd.DataFrame({"lat": [values["Latitude"]], "lon": [values["Longitude"]]}))


main()
