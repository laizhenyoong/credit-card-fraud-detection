"""FastAPI scoring service - the single scoring authority for the pipeline.

Run:  uv run uvicorn api:app --app-dir src --port 8000
Rationale in docs/03-serving-fastapi.md.
"""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, create_model

from scoring import prepare_features, raw_anomaly_score, risk_score

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.joblib"

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup, not per request: deserializing 300 trees takes
    # seconds; scoring against the loaded model takes milliseconds.
    state.update(joblib.load(MODEL_PATH))
    yield
    state.clear()


app = FastAPI(title="Fraud scoring API", lifespan=lifespan)

# V1..V28 are generated rather than hand-written 28 times; Amount and the
# optional transaction_id are the only fields with extra semantics.
Transaction = create_model(
    "Transaction",
    **{f"V{i}": (float, ...) for i in range(1, 29)},
    Amount=(float, Field(ge=0)),
    transaction_id=(str | None, None),
)


class ScoreResponse(BaseModel):
    transaction_id: str | None
    risk_score: float
    raw_score: float
    flagged: bool
    risk_threshold: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": state["metrics"]}


@app.post("/score", response_model=ScoreResponse)
def score(txn: Transaction) -> ScoreResponse:  # sync def: sklearn inference is
    # CPU-bound, so FastAPI runs this in its threadpool instead of blocking the
    # event loop.
    row = pd.DataFrame([txn.model_dump(exclude={"transaction_id"})])
    raw = float(raw_anomaly_score(state["model"], prepare_features(row))[0])
    risk = float(risk_score(np.array([raw]), state["reference_scores"])[0])
    return ScoreResponse(
        transaction_id=txn.transaction_id,
        risk_score=round(risk, 6),
        raw_score=round(raw, 6),
        flagged=risk >= state["risk_threshold"],
        risk_threshold=state["risk_threshold"],
    )
