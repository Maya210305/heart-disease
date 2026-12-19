"""Steps 8-9: Flask app that serves predictions from the saved model.

Run:
    python app.py
Then open http://127.0.0.1:5000
"""
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE = Path(__file__).parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", BASE / "model"))

app = Flask(__name__)
model = joblib.load(MODEL_DIR / "heart_model.joblib")
meta = json.loads((MODEL_DIR / "metrics.json").read_text())

NUMERIC = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
CATEGORICAL = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
ALLOWED = {
    "Sex": {"M", "F"},
    "ChestPainType": {"TA", "ATA", "NAP", "ASY"},
    "RestingECG": {"Normal", "ST", "LVH"},
    "ExerciseAngina": {"Y", "N"},
    "ST_Slope": {"Up", "Flat", "Down"},
}
RANGES = {  # sanity limits for user input: (min, max)
    "Age": (1, 120),
    "RestingBP": (50, 250),
    "Cholesterol": (50, 700),
    "FastingBS": (0, 1),
    "MaxHR": (50, 250),
    "Oldpeak": (-3, 8),
}


def parse(form) -> pd.DataFrame:
    row = {}
    for col in NUMERIC:
        raw = str(form.get(col, "")).strip()
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"{col} must be a number.")
        lo, hi = RANGES[col]
        if not lo <= value <= hi:
            raise ValueError(f"{col} must be between {lo} and {hi}.")
        row[col] = value
    for col in CATEGORICAL:
        value = str(form.get(col, ""))
        if value not in ALLOWED[col]:
            raise ValueError(f"Invalid value for {col}.")
        row[col] = value
    return pd.DataFrame([row])[NUMERIC + CATEGORICAL]


@app.route("/")
def index():
    return render_template("index.html", defaults=meta["form_defaults"], metrics=meta)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or request.form
    try:
        X = parse(data)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    proba = float(model.predict_proba(X)[0, 1])
    return jsonify(
        {
            "prediction": int(proba >= 0.5),
            "probability": round(proba, 4),
            "label": "Heart disease likely" if proba >= 0.5 else "Heart disease unlikely",
        }
    )


if __name__ == "__main__":
    app.run(debug=True)
