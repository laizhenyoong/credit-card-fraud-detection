# Increment 4: Real Time — Kafka Streaming

*Code: `docker-compose.yml`, `src/producer.py`, `src/consumer.py`.*

## 1. Why a log, not just HTTP calls

The producer could POST straight to the API — so what does Kafka buy?

- **Decoupling & durability.** Transactions land in a durable, append-only log. If the scoring consumer crashes or the API restarts, nothing is lost; the consumer resumes from its last committed offset. With direct HTTP, a scorer outage drops transactions on the floor.
- **Backpressure by design.** A traffic spike piles up in the topic and the consumer drains it at its own pace, rather than overwhelming the scorer. (Visible in our own demo: the producer replays faster than ~55 scores/sec and the consumer catches up afterward.)
- **Replay.** Reset the consumer group's offset and re-score history with a new model — the exact mechanism you'd use to backtest a retrained detector.
- **Fan-out.** A second consumer group (analytics, archiving) reads the same stream independently, without coordination with the scorer.

This is the standard shape of real payment pipelines: the stream is the source of truth; services hang off it.

## 2. Kafka in five concepts

- **Topic** — a named, append-only log of messages (`transactions`, `fraud-alerts`).
- **Partition** — a topic is split into ordered shards; ordering is guaranteed *within* a partition only. Partitions are the unit of parallelism. (We use 1 — a single consumer, no ordering concerns.)
- **Offset** — a message's position in its partition. Consumers don't delete messages; they just remember how far they've read.
- **Consumer group** — consumers sharing a `group_id` split a topic's partitions among themselves; each group gets every message exactly once *per group*. Our scorer is group `fraud-scorer`; a future dashboard would be its own group reading the same topic.
- **Broker** — the server holding partitions. One in dev; clustered with replication in production.

**KRaft mode:** Kafka historically outsourced cluster metadata (which broker leads which partition, …) to ZooKeeper, a separate consensus service. Since Kafka 3.3, the brokers run their own Raft quorum instead — one system, one config. Our single container plays both `broker` and `controller` roles.

## 3. The docker-compose listener dance

The only genuinely confusing part of a Kafka dev setup:

```yaml
KAFKA_LISTENERS:            PLAINTEXT://0.0.0.0:9092, CONTROLLER://0.0.0.0:9093
KAFKA_ADVERTISED_LISTENERS: PLAINTEXT://localhost:9092
```

A Kafka client connects twice: first to any **bootstrap** address to fetch cluster metadata, then to the address the broker *advertises* for the actual data connection. `LISTENERS` is where the broker binds sockets; `ADVERTISED_LISTENERS` is what it tells clients to dial. Since our clients live on the host, the broker must advertise `localhost:9092` — advertising its container-internal hostname would make every client's second connection fail. (The classic "I can connect but nothing works" Kafka bug.)

`AUTO_CREATE_TOPICS_ENABLE: true` keeps the demo frictionless — topics appear on first use with defaults (1 partition). Production disables this and provisions topics deliberately (partition count, retention, replication).

## 4. The replay producer

`producer.py` replays **only the held-out test window** (hours 36.9–48) — the model has never seen these transactions, so the stream behaves like genuinely new traffic. Replaying training data would demo inflated accuracy: leakage again, in streaming clothes.

**Pacing:** the dataset's own `Time` column drives the schedule, compressed by `--speed`. Each transaction is sent when `(its Time − first Time) / speed` wall-clock seconds have elapsed — so bursts stay bursts and quiet night hours stay (proportionally) quiet, unlike a fixed `sleep(0.01)` loop. At the default `--speed 600`, the 11-hour test window replays in ~67 minutes; crank it for a faster demo.

**The label rides along** in each message for demo evaluation (the consumer prints `truth=fraud/legit` per alert). The scoring path never reads it — a real stream wouldn't have it. It exists so *you* can watch precision happen live.

## 5. The scoring consumer

For each message: POST to `/score`, and if `flagged`, publish the transaction + risk score to `fraud-alerts` — the topic a case-management system or on-call alerting would consume.

**Manual offset commits, after scoring** (`enable_auto_commit=False`): if the consumer crashes mid-work, uncommitted messages are redelivered on restart. That's **at-least-once** delivery — a transaction might be scored twice, but never silently skipped. The default (auto-commit every 5 s in the background) can commit offsets for messages you haven't finished processing, silently dropping them on a crash. For fraud detection, duplicate alerts are annoying; missed transactions are unacceptable — so at-least-once is the right side to err on.

## 6. Measured demo run

3,000 test-window transactions replayed through the full pipeline (producer → Kafka → consumer → API → `fraud-alerts`):

- 19 alerts raised = 0.63% alert rate (tracking the 0.5% budget)
- 3 true frauds in the slice; 1 caught — including a **€0.00 authorization-check fraud** (the card-testing pattern from increment 1)
- Alerts landed in `fraud-alerts` with full payload + risk score
- Sustained scoring throughput ~55 tx/s, limited by the synchronous one-at-a-time HTTP loop

Small-sample caveat: 3 frauds tell you nothing statistically — the honest numbers are the full-test-window evaluation in docs/02 §6 (12% precision, 48% recall at budget). The demo's value is watching the *mechanics* work: backpressure, alert routing, ground-truth echo.

## 7. What production would add (deliberately not built)

- **Schema registry** (Avro/Protobuf) instead of loose JSON — producers and consumers evolve safely.
- **Multiple partitions keyed by card/merchant ID** — parallel consumers with per-key ordering.
- **Dead-letter topic** for messages that fail scoring repeatedly; retries with backoff around the API call (the demo consumer just crashes — acceptable only because of at-least-once redelivery).
- **Batching** (score N transactions per API call) or async requests — the ~55 tx/s ceiling is the sync loop, not the model (~18 ms includes HTTP; the forest itself is sub-ms).
- **Monitoring:** consumer lag (how far behind the log's head) is *the* health metric of a streaming system.

## Key takeaways

1. The log decouples producers from consumers: durability, backpressure, replay, fan-out.
2. Offsets + consumer groups are Kafka's whole consumption model; everything else is configuration.
3. Advertised listeners exist because clients connect twice; dev setups must advertise `localhost`.
4. Replay the *held-out* window — leakage applies to demos too.
5. Commit offsets after processing: at-least-once, because a missed transaction is worse than a duplicate alert.
