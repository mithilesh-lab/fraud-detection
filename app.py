import sqlite3
from datetime import datetime

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Fraud Detection API")

model = joblib.load("model/fraud_model.pkl")
scaler = joblib.load("model/scaler.pkl")
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

# --- SQL: log every prediction to a SQLite database ---
def init_db():
    conn = sqlite3.connect("predictions.db")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            amount REAL,
            fraud_probability REAL,
            is_fraud INTEGER
        )"""
    )
    conn.commit()
    conn.close()

init_db()

class Transaction(BaseModel):
    v: list[float]      # the 28 anonymized features V1..V28
    amount: float

@app.post("/predict")
def predict(t: Transaction):
    if len(t.v) != 28:
        raise HTTPException(status_code=400, detail="v must contain exactly 28 values")

    scaled_amount = scaler.transform(pd.DataFrame({"Amount": [t.amount]}))[0][0]
    row = pd.DataFrame([t.v + [scaled_amount]], columns=FEATURES)

    prob = float(model.predict_proba(row)[0][1])
    is_fraud = int(prob >= 0.5)

    conn = sqlite3.connect("predictions.db")
    conn.execute(
        "INSERT INTO predictions (created_at, amount, fraud_probability, is_fraud) VALUES (?, ?, ?, ?)",
        (datetime.now().isoformat(), t.amount, prob, is_fraud),
    )
    conn.commit()
    conn.close()

    return {"fraud_probability": round(prob, 4), "is_fraud": bool(is_fraud)}

@app.get("/stats")
def stats():
    conn = sqlite3.connect("predictions.db")
    total, flagged = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(is_fraud), 0) FROM predictions"
    ).fetchone()
    conn.close()
    return {"total_predictions": total, "flagged_as_fraud": flagged}