"""Scoring consumer: reads transactions from Kafka, scores each via the FastAPI
service, and routes flagged ones to the fraud-alerts topic.

Usage: uv run src/consumer.py [--bootstrap localhost:9092] [--api http://localhost:8000]
Rationale in docs/04-kafka-streaming.md.
"""

import argparse
import json

import httpx
from kafka import KafkaConsumer, KafkaProducer

TRANSACTIONS_TOPIC = "transactions"
ALERTS_TOPIC = "fraud-alerts"
SCORE_FIELDS = [f"V{i}" for i in range(1, 29)] + ["Amount", "transaction_id"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", default="localhost:9092")
    parser.add_argument("--api", default="http://localhost:8000")
    args = parser.parse_args()

    consumer = KafkaConsumer(
        TRANSACTIONS_TOPIC,
        bootstrap_servers=args.bootstrap,
        group_id="fraud-scorer",
        value_deserializer=lambda b: json.loads(b.decode()),
        auto_offset_reset="earliest",
        # Commit manually *after* scoring: crash mid-batch means reprocessing
        # (at-least-once), never silently skipped transactions.
        enable_auto_commit=False,
    )
    alert_producer = KafkaProducer(
        bootstrap_servers=args.bootstrap,
        value_serializer=lambda d: json.dumps(d).encode(),
    )
    client = httpx.Client(base_url=args.api, timeout=10)

    # Running demo stats; label is ground truth riding along for evaluation only
    scored = flagged = true_positives = frauds_seen = 0

    print(f"consuming from '{TRANSACTIONS_TOPIC}', alerts to '{ALERTS_TOPIC}' ...")
    for message in consumer:
        txn = message.value
        payload = {k: txn[k] for k in SCORE_FIELDS}
        result = client.post("/score", json=payload).json()

        scored += 1
        label = txn.get("label")
        frauds_seen += label == 1
        if result["flagged"]:
            flagged += 1
            true_positives += label == 1
            alert = {**payload, "risk_score": result["risk_score"], "Time": txn["Time"]}
            alert_producer.send(ALERTS_TOPIC, alert)
            truth = {1: "fraud", 0: "legit"}.get(label, "?")
            print(f"ALERT {txn['transaction_id']}  risk={result['risk_score']:.4f} "
                  f"amount=EUR {txn['Amount']:.2f}  truth={truth}", flush=True)

        consumer.commit()
        if scored % 500 == 0:
            print(f"-- scored {scored:,} | alerts {flagged} "
                  f"({true_positives} were real fraud) | fraud in stream {frauds_seen}",
                  flush=True)


if __name__ == "__main__":
    main()
