# Credit Card Fraud Detection — Real-Time Scoring Pipeline

A Stripe-Radar-style fraud detector, built as a learning project: an Isolation Forest trained on the [Kaggle credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), served behind a FastAPI risk-scoring endpoint, with Kafka replaying transactions through it in (compressed) real time.

```
                        ┌─────────────────────┐
 creditcard.csv ──────▶ │  src/train.py        │──▶ models/model.joblib
 (offline, once)        │  (Isolation Forest)  │
                        └─────────────────────┘
                                                        offline
 ───────────────────────────────────────────────────────────────
                                                        runtime
 ┌──────────────┐    transactions     ┌──────────────┐
 │ src/          │──▶ (Kafka topic) ──▶│ src/         │
 │ producer.py   │                     │ consumer.py  │
 └──────────────┘                      └──────┬───────┘
                                              │ POST /score
                                        ┌─────▼──────┐
                      fraud-alerts  ◀── │ src/api.py │ ◀── model.joblib
                      (Kafka topic)     │  FastAPI   │     loaded at startup
                                        └────────────┘
```

## The docs are the point

Every increment has a rationale doc explaining the theory and each design decision, with measured numbers:

1. [The dataset and the problem](docs/01-dataset-and-problem.md) — PCA anonymization, the 0.17% base-rate problem, why unsupervised anomaly detection, temporal splits
2. [Isolation Forest](docs/02-isolation-forest.md) — how isolation scoring works, the 4× evaluation-leakage finding, alert budgets, the `max_samples` experiment
3. [Serving with FastAPI](docs/03-serving-fastapi.md) — single scoring authority, lifespan loading, sync-vs-async, schema validation
4. [Kafka streaming](docs/04-kafka-streaming.md) — logs vs HTTP, offsets and consumer groups, listeners, at-least-once delivery

## Results (honest, temporal-split evaluation)

Trained on the first 36.9 hours, evaluated on the never-seen final 11 hours:

| | |
|---|---|
| Average precision (PR-AUC) | **0.078** (baseline: 0.0013) |
| At the deployed 0.5% alert budget | **12.2% precision, 48.1% recall** |
| Same model, leaky random split | AP 0.323 — see docs/02 §4 for why that number is a lie |

## Quickstart

Requires: Python 3.12+, [uv](https://docs.astral.sh/uv/), Docker. Download `creditcard.csv` from Kaggle into `data/`.

```bash
uv sync                                              # install dependencies
uv run src/train.py                                  # train + evaluate (~2 min)
docker compose up -d                                 # Kafka (KRaft, single node)
uv run uvicorn api:app --app-dir src --port 8000     # scoring API (terminal 1)
uv run src/consumer.py                               # scoring consumer (terminal 2)
uv run src/producer.py --speed 3600 --limit 5000     # replay transactions (terminal 3)
```

Watch the consumer print `ALERT ...  risk=0.9978  amount=EUR 0.00  truth=fraud` lines as flagged transactions route to the `fraud-alerts` topic. Exploration figures: `uv run scripts/explore.py`.

## Recorded assumptions & known limitations

- Clients send PCA-transformed features (that's what the dataset provides); a real deployment would transform raw fields server-side.
- `Time` is excluded from features (dataset-relative offset); hour-of-day feature engineering is future work.
- Threshold is a training-traffic percentile; production would recalibrate on a rolling window.
- Single Kafka partition, sync consumer loop (~55 tx/s ceiling), no schema registry / DLQ / retries — see docs/04 §7.
- Next planned increment: autoencoder comparison against the 12%-precision/48%-recall baseline.
