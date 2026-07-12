"""Train the fraud detection model and save it for serving.

Pipeline matches notebooks/03_model_iteration.ipynb's winning run:
dedup -> chronological 70/30 split -> scale Time/Amount -> XGBoost
with scale_pos_weight for class imbalance.
"""

import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

DATA_PATH = Path(__file__).parent.parent / "data" / "creditcard.csv"
MODELS_DIR = Path(__file__).parent.parent / "models"

df = pd.read_csv(DATA_PATH)
df = df.drop_duplicates().sort_values("Time").reset_index(drop=True)

split_idx = int(len(df) * 0.7)
train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]

feature_cols = [c for c in df.columns if c != "Class"]
scale_cols = ["Time", "Amount"]

scaler = StandardScaler()
train_X = train_df[feature_cols].copy()
test_X = test_df[feature_cols].copy()
train_X[scale_cols] = scaler.fit_transform(train_X[scale_cols])
test_X[scale_cols] = scaler.transform(test_X[scale_cols])

train_y, test_y = train_df["Class"], test_df["Class"]

neg, pos = (train_y == 0).sum(), (train_y == 1).sum()
model = XGBClassifier(random_state=42, eval_metric="aucpr", scale_pos_weight=neg / pos)
model.fit(train_X, train_y)

test_scores = model.predict_proba(test_X)[:, 1]
pr_auc = average_precision_score(test_y, test_scores)
print(f"PR-AUC: {pr_auc:.4f}")

MODELS_DIR.mkdir(exist_ok=True)
with open(MODELS_DIR / "model.pkl", "wb") as f:
    pickle.dump(model, f)
with open(MODELS_DIR / "scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print(f"Saved model and scaler to {MODELS_DIR}")
