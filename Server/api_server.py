# api_server.py - serves the trained model. Send the last 30+ hours of KPIs of ONE tower, get a risk score back.
from flask import Flask, request, jsonify
import joblib, pandas as pd
from features import clean, add_features

bundle = joblib.load("../models/tower_model.pkl")
MODEL, FEATS, TH = bundle["model"], bundle["features"], bundle["threshold"]
app = Flask(__name__)

@app.route("/ping")
def ping():
    return "ok"

@app.route("/predict", methods=["POST"])
def predict():
    rows = request.get_json()["readings"]            # list of dicts, oldest first, one per hour
    df = pd.DataFrame(rows)
    for c in df.columns.drop("timestamp"):
        df[c] = pd.to_numeric(df[c], errors="coerce")      # null -> NaN
    if len(df) < 30:
        return jsonify(error="need at least 30 hourly readings"), 400
    df["tower_id"] = df.get("tower_id", 0)
    df["outage"] = 0
    x = add_features(clean(df)).iloc[[-1]]            # features of the LAST hour only
    if x[FEATS].isna().any(axis=1).iloc[0]:
        return jsonify(error="missing values in the latest window"), 400
    p = float(MODEL.predict_proba(x[FEATS])[:, 1][0])
    return jsonify(risk=round(p, 3), alert=bool(p >= TH), threshold=round(TH, 3))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
