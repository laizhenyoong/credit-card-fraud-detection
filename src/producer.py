"""Replay producer: streams the held-out test window into Kafka as if live.

Only the test window is replayed - the model never saw those transactions, so
the stream behaves like genuinely new traffic. Pacing follows the dataset's own
Time column, compressed by --speed.

Usage: uv run src/producer.py [--speed 600] [--limit N] [--bootstrap localhost:9092]
Rationale in docs/04-kafka-streaming.md.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from kafka import KafkaProducer

from scoring import temporal_split

ROOT = Path(__file__).resolve().parent.parent
TOPIC = "transactions"
FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed", type=float, default=600,
                        help="time compression factor (600 = 10 minutes of dataset time per wall-clock second)")
    parser.add_argument("--limit", type=int, default=None,
                        help="stop after N transactions (default: whole test window)")
    parser.add_argument("--bootstrap", default="localhost:9092")
    args = parser.parse_args()

    df = pd.read_csv(ROOT / "data" / "creditcard.csv")
    _, test_df = temporal_split(df)
    test_df = test_df.sort_values("Time")
    if args.limit:
        test_df = test_df.head(args.limit)

    producer = KafkaProducer(
        bootstrap_servers=args.bootstrap,
        value_serializer=lambda d: json.dumps(d).encode(),
    )

    t0_data = test_df["Time"].iloc[0]
    t0_wall = time.monotonic()
    sent = 0
    for idx, row in test_df.iterrows():
        # Sleep until this transaction's compressed timestamp comes due
        due = t0_wall + (row["Time"] - t0_data) / args.speed
        delay = due - time.monotonic()
        if delay > 0:
            time.sleep(delay)

        message = {c: float(row[c]) for c in FEATURE_COLS}
        message["transaction_id"] = f"tx-{idx}"
        message["Time"] = float(row["Time"])
        # Ground-truth label rides along for demo evaluation only; the scoring
        # path never reads it (a real stream would not have it).
        message["label"] = int(row["Class"])
        producer.send(TOPIC, message)

        sent += 1
        if sent % 500 == 0:
            print(f"sent {sent:,} transactions "
                  f"(dataset hour {row['Time']/3600:.2f})", flush=True)

    producer.flush()
    print(f"done: {sent:,} transactions replayed")


if __name__ == "__main__":
    main()
