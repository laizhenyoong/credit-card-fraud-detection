# Part 4: Real-Time Streaming with Kafka

*Beginner-friendly version. Code: `docker-compose.yml`, `src/producer.py`, `src/consumer.py`.*

Part 3 gave us an API that can score one transaction at a time. This part connects it to a simulated live stream of transactions, using a tool called **Kafka**. If you've never used Kafka before, this doc builds it up from nothing.

## 1. What problem is Kafka even solving here?

The simplest possible design: whatever program is generating transactions just sends each one directly to our scoring API with an HTTP request. Why complicate that with an entire extra system?

Because a direct connection like that is fragile in a few specific ways:

- **If the scoring API goes down for a second, you lose transactions.** There's nowhere for them to wait — they just fail.
- **If transactions arrive in a sudden burst,** the API has to handle that burst right now, at whatever pace it arrives, or start dropping requests.
- **You can't "replay" the past.** If you improve your model and want to see how it would have scored last week's traffic, there's no record to replay from — it's gone the moment it was sent.
- **Only one thing can listen at a time,** unless you build your own fan-out logic yourself.

Kafka is, at its core, a **durable, ordered, append-only log** that sits between the thing producing data and the thing consuming it. "Append-only log" is the whole concept — imagine a text file that things get added to the end of, and nothing ever gets edited or deleted, only appended and eventually read. That one idea solves all four problems above: things get written to the log durably (survives a crash), readers pull from it at their own pace (no forced burst-handling), you can rewind and re-read from any earlier point (replay), and multiple independent readers can each read the whole log without interfering with each other (fan-out).

This is genuinely how real payment systems are usually built: the stream of events is the source of truth, and services like fraud scoring just read from it.

## 2. Five words you need before anything else makes sense

- **Topic** — a named log. Think of it like a named folder for one kind of event. We use two: `transactions` (raw incoming transactions) and `fraud-alerts` (transactions we decided to flag).
- **Partition** — a topic's log is actually split into one or more separate ordered logs, called partitions, so that multiple readers can work on different pieces in parallel. Order is only guaranteed *within* a single partition, not across the whole topic. We use just 1 partition — we don't need parallelism here, and it keeps ordering simple.
- **Offset** — a message's numbered position within its partition, like a line number. Kafka doesn't delete messages after they're read — it just remembers, per reader, how far that reader has gotten.
- **Consumer group** — a named team of readers. Kafka guarantees that every message in a topic gets delivered to each *group* exactly once, splitting the work among whichever readers currently belong to that group. Our scorer belongs to group `fraud-scorer`. If we later added a separate analytics tool reading the same topic, it would just use a different group name, and would independently get its own full copy of every message.
- **Broker** — the actual server process holding the data. We run one, for a simple local setup; a real deployment runs several, replicating data between them so no single machine failing loses anything.

**A short historical note, if you're following along in the config:** older versions of Kafka needed a separate system called ZooKeeper just to keep track of cluster bookkeeping (which broker is in charge of which partition, etc). Since Kafka 3.3, brokers can manage that bookkeeping themselves using a built-in coordination protocol called Raft — no separate system needed. This is called **KRaft mode**, and it's what our single container uses, playing both the "broker" (stores data) and "controller" (does bookkeeping) roles at once.

## 3. The one genuinely confusing config setting

Everything else about running Kafka locally is fairly mechanical, except this:

```yaml
KAFKA_LISTENERS:            PLAINTEXT://0.0.0.0:9092, CONTROLLER://0.0.0.0:9093
KAFKA_ADVERTISED_LISTENERS: PLAINTEXT://localhost:9092
```

Here's why this exists. When a Kafka client (like our producer or consumer script) wants to talk to Kafka, it actually connects *twice*: first to some known starting address just to ask "what's the actual address I should use?", and Kafka answers with an address, and then the client connects *again*, to that answered address, for the real work.

- `LISTENERS` is where the broker actually opens up a network socket to accept connections — this is from the broker's own point of view, inside its container.
- `ADVERTISED_LISTENERS` is the address the broker *tells clients to use* for that second connection.

Since our scripts run on the host machine (outside Docker), not inside the Kafka container, the broker needs to advertise `localhost:9092` — the address that actually reaches it *from the host's point of view*. If it advertised its internal container hostname instead, the first connection would succeed (it's just asking a question), but the second one would silently fail, because the host has no idea what that internal hostname means. This exact mismatch is a famously confusing beginner Kafka bug — "I can connect, but then nothing works" — and now you know why it happens.

One more convenience setting: `AUTO_CREATE_TOPICS_ENABLE: true` means a topic like `transactions` just appears automatically the first time anything tries to use it, with reasonable defaults. That's great for a demo, and turned off deliberately in production, where you want to decide these settings (how many partitions, how long to keep data, etc) up front instead of by accident.

## 4. The producer: replaying transactions as if they were happening live

`producer.py` takes the same dataset from Part 1, but only replays the **held-out test window** (the last 30% by time, hours 36.9 to 48) — the same slice the model never saw during training. If we replayed training data instead, the model would look artificially good at "detecting" transactions it had literally already memorized — the exact leakage mistake from Part 2, just wearing a different costume.

**How it paces itself:** rather than sending transactions as fast as possible, or on a fixed timer, the producer uses each transaction's original `Time` value to recreate the actual rhythm of the data — bursts of activity stay bursts, quiet overnight stretches stay quiet — just sped up by a `--speed` multiplier. At the default speed (600x), the roughly 11-hour test window plays out in about 67 minutes; turn the speed up for a faster demo.

**The fraud label rides along in each message, purely so you can watch and verify.** The scoring logic never looks at it — a real live feed obviously wouldn't have an answer key attached. It's there so that when you watch the consumer's logs, you can see it print things like "flagged, and it really was fraud" or "flagged, but it wasn't" in real time.

## 5. The consumer: the thing that actually calls the API

For every transaction it reads off the `transactions` topic, the consumer sends it to our `/score` API (Part 3), and if the response says `flagged: true`, it writes that transaction (plus its risk score) to the `fraud-alerts` topic — which in a real system, some alerting tool or human review queue would be watching.

**A deliberate choice: commit progress only after scoring succeeds** (`enable_auto_commit=False` in the code). Here's why this matters: Kafka's default behavior is to automatically mark messages as "done" every few seconds in the background, regardless of whether your code actually finished handling them. If your program crashes between "Kafka marked it done" and "your code actually processed it," that message is gone forever — silently skipped. By only marking a message done *after* we've successfully scored it, a crash just means we might re-read and re-score a message we already handled — a duplicate, not a loss. This pattern is called **at-least-once delivery**, and the trade-off it makes is exactly right for fraud detection: a duplicate alert is mildly annoying; a silently skipped transaction is not acceptable.

## 6. What actually happened when we ran this

We replayed all 3,000 test-window transactions through the full pipeline (producer → Kafka → consumer → scoring API → alerts topic) and watched:

- 19 transactions got flagged — 0.63% of traffic, reasonably close to our target 0.5% budget from Part 2.
- Of the 3 actual frauds in this particular slice, 1 was caught — including one that was a **€0.00 "is this card still valid" test charge**, the exact card-testing pattern flagged in Part 1.
- Every alert landed correctly in the `fraud-alerts` topic with its full data and risk score attached.
- The pipeline sustained about 55 transactions per second, limited by the consumer sending one HTTP request at a time and waiting for each reply before starting the next.

Worth being honest about: 3 total frauds in this slice is much too small a sample to draw any real conclusion from — the trustworthy numbers are the full-test-window results from Part 2 section 7 (12% precision, 48% recall at our chosen budget). What this demo actually proves is that the *machinery* works end-to-end: messages flow, backpressure behaves, alerts get routed, and ground truth lines up with what we'd expect.

## 7. What a real production version would add that we didn't build

Worth naming explicitly, since knowing what's missing is as valuable as knowing what's there:

- **A schema registry** (using a format like Avro or Protobuf instead of loose JSON) — this lets producers and consumers change their message formats over time without breaking each other.
- **Multiple partitions, keyed by card or merchant ID** — would let multiple consumers work in parallel while still guaranteeing all events for one card stay in order.
- **A "dead letter" topic** for messages that keep failing to score, plus retry logic with backoff around the API call. Our demo consumer just crashes on a persistent failure — acceptable only because at-least-once delivery means nothing gets lost, just delayed.
- **Batching or concurrent requests** instead of one-at-a-time scoring — our ~55/sec ceiling comes entirely from waiting for each HTTP round-trip in sequence; the model itself scores in under a millisecond.
- **Monitoring consumer lag** — how far behind the front of the log a consumer has fallen — which is the single most important health signal for any streaming system like this.

## Five things to remember

1. A log-based system (Kafka) decouples producers from consumers, giving you durability, natural backpressure, replay, and fan-out — all from one simple idea: an append-only log.
2. Offsets plus consumer groups are the entire mental model for how Kafka consumption works; everything else is configuration around that idea.
3. The "advertised listener" setting exists because clients connect in two steps — get this wrong locally and you'll see the classic "connects fine, then does nothing" bug.
4. Replay the held-out data, never the training data — leakage is a mistake you can make in a live demo just as easily as in an offline evaluation.
5. Only mark a message as "done" after you've actually finished processing it — a duplicate alert is a minor annoyance; a silently dropped transaction is not.
