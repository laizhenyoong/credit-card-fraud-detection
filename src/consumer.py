"""Score streamed transactions via the /predict API and publish flagged
ones to the "fraud-alerts" Kafka topic."""

import json

import requests
from confluent_kafka import Consumer, Producer

API_URL = "http://127.0.0.1:8000/predict"
IN_TOPIC = "transactions"
ALERT_TOPIC = "fraud-alerts"

consumer = Consumer({
    "bootstrap.servers": "localhost:9092",
    "group.id": "fraud-scorer",
    "auto.offset.reset": "earliest",
})
consumer.subscribe([IN_TOPIC])
alert_producer = Producer({"bootstrap.servers": "localhost:9092"})

print(f"Scoring '{IN_TOPIC}' -> alerts on '{ALERT_TOPIC}'...")
scored = flagged = 0
try:
    while True:
        msg = consumer.poll(1.0)
        if msg is None:
            continue
        if msg.error():
            print(f"Consumer error: {msg.error()}")
            continue

        transaction = json.loads(msg.value())
        true_label = transaction.pop("Class")  # never sent to the model
        result = requests.post(API_URL, json=transaction).json()
        scored += 1

        if result["flagged"]:
            flagged += 1
            alert = {**transaction, "risk_score": result["risk_score"], "Class": true_label}
            alert_producer.produce(ALERT_TOPIC, json.dumps(alert).encode())
            alert_producer.poll(0)
            print(f"ALERT: Time={transaction['Time']:.0f} Amount={transaction['Amount']:.2f} "
                  f"risk={result['risk_score']:.4f} true_label={int(true_label)}", flush=True)

        if scored % 1000 == 0:
            print(f"  scored {scored}, flagged {flagged}", flush=True)
except KeyboardInterrupt:
    pass
finally:
    alert_producer.flush()
    consumer.close()
    print(f"Scored {scored}, flagged {flagged}.")
