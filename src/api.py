"""Serve fraud predictions using the model trained by train.py."""

import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODELS_DIR = Path(__file__).parent.parent / "models"
THRESHOLD = 0.9789

with open(MODELS_DIR / "model.pkl", "rb") as f:
    model = pickle.load(f)
with open(MODELS_DIR / "scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

feature_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
scale_cols = ["Time", "Amount"]

app = FastAPI()


class Transaction(BaseModel):
    Time: float
    Amount: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float


@app.post("/predict")
def predict(transaction: Transaction):
    row = pd.DataFrame([transaction.model_dump()])[feature_cols]
    row[scale_cols] = scaler.transform(row[scale_cols])

    risk_score = float(model.predict_proba(row)[:, 1][0])
    return {
        "risk_score": risk_score,
        "threshold": THRESHOLD,
        "flagged": risk_score >= THRESHOLD,
    }
