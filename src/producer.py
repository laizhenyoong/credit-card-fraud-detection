"""Replay held-out test transactions onto the "transactions" Kafka topic.

Reproduces train.py's split so we only stream rows the model never saw.
Messages include the true Class label for post-hoc verification; the
consumer must not use it for scoring. Usage: producer.py [max_rows]
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd
from confluent_kafka import Producer

DATA_PATH = Path(__file__).parent.parent / "data" / "creditcard.csv"
TOPIC = "transactions"
RATE_PER_SEC = 50

df = pd.read_csv(DATA_PATH)
df = df.drop_duplicates().sort_values("Time").reset_index(drop=True)
test_df = df.iloc[int(len(df) * 0.7):]

if len(sys.argv) > 1:
    test_df = test_df.head(int(sys.argv[1]))

producer = Producer({"bootstrap.servers": "localhost:9092"})

print(f"Replaying {len(test_df)} transactions at {RATE_PER_SEC}/sec...")
for i, (_, row) in enumerate(test_df.iterrows()):
    producer.produce(TOPIC, json.dumps(row.to_dict()).encode())
    producer.poll(0)
    time.sleep(1 / RATE_PER_SEC)
    if (i + 1) % 1000 == 0:
        print(f"  sent {i + 1}")

producer.flush()
print("Done.")
