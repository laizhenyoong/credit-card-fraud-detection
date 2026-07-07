"""Shared feature preparation and risk scoring.

Both train.py and api.py import from here so the transformation applied at
training time and at serving time can never drift apart.
Rationale in docs/02-isolation-forest.md.
"""

import numpy as np
import pandas as pd

# V1-V28 plus log-transformed Amount. Time is deliberately excluded: it is a
# dataset-relative offset that has no meaning for a future transaction.
FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["log_amount"]

TRAIN_FRACTION = 0.7  # temporal split: first 70% of transactions train, rest test


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw transaction columns (V1..V28, Amount) to the model's feature matrix."""
    X = df[[f"V{i}" for i in range(1, 29)]].copy()
    X["log_amount"] = np.log1p(df["Amount"])
    return X


def temporal_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split on the Time quantile so the test set is strictly in the future."""
    cutoff = df["Time"].quantile(TRAIN_FRACTION)
    return df[df["Time"] <= cutoff], df[df["Time"] > cutoff]


def raw_anomaly_score(model, X: pd.DataFrame) -> np.ndarray:
    """Higher = more anomalous (sklearn's score_samples is higher = more normal)."""
    return -model.score_samples(X)


def risk_score(raw: np.ndarray, reference_scores: np.ndarray) -> np.ndarray:
    """Empirical percentile of a raw score against the training distribution.

    risk 0.998 means "more anomalous than 99.8% of training traffic" - directly
    interpretable, and it turns the threshold into an alert-budget knob.
    reference_scores must be sorted ascending.
    """
    idx = np.searchsorted(reference_scores, raw, side="right")
    return idx / len(reference_scores)
