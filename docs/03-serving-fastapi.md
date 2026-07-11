# Part 3: Serving the Model — Turning It Into an API

*Beginner-friendly version. Code: `src/api.py`. Run: `uv run uvicorn api:app --app-dir src --port 8000`.*

Part 2 ended with a trained model saved to a file. A file sitting on disk is useless to anyone else — this part turns it into something other programs can actually call over the network: a web API.

## 1. Why wrap it in an API instead of just importing the model everywhere?

You might think: why not just have every piece of code that needs a score `import` the model directly and call it? Because then every consumer — the Kafka pipeline in Part 4, test scripts, a future dashboard — would each be loading their own copy of the model, and each one would need its own copy of the exact feature-preparation logic. If that logic ever drifted even slightly between copies, two parts of the system could quietly disagree about a transaction's risk, and you might never notice.

Instead, we build one small web service that owns the model. Everything that needs a score sends an HTTP request to it. This gives us:

- **One place that answers "how risky is this transaction?"** — testable on its own with a simple `curl` command, and upgradable later without touching anything else.
- **One copy of the feature-prep logic**, shared correctly by construction rather than by discipline.

This is also how real systems like Stripe's fraud tooling are shaped: scoring is a service that sits in the path of a payment; everything else (queues, streams, dashboards) is built around it.

## 2. Loading the model once, not on every request

Loading the model file — 300 trees worth of data — takes a noticeable fraction of a second. Doing that on *every single request* would make the API painfully slow. So instead, we load the model exactly once, right when the server starts up, and keep it sitting in memory. Every request afterward just uses that already-loaded copy.

FastAPI has a specific place for "run this code once when the server starts, and this other code once when it shuts down" — it's called a **lifespan handler**. (If you've seen older FastAPI tutorials use `@app.on_event("startup")`, this is the newer, recommended replacement for the same idea.)

The payoff: once the server is running, scoring a transaction takes about **18 milliseconds** end-to-end, including all the network overhead of the HTTP request itself — fast enough to feel instant for a demo like this. (A real production system serving heavy traffic would care about a lot more — like the *worst-case* response time under load, not just the typical one, and might squeeze the model to run faster too. That's out of scope here.)

## 3. Checking that incoming data actually makes sense

Before we let a transaction anywhere near the model, we check that it's actually shaped correctly: are all 28 `V` columns present, and are they numbers? Is `Amount` zero or positive (a negative amount makes no sense)? This is done with a library called **Pydantic**, which lets you describe "what a valid request looks like" and automatically rejects anything that doesn't match, with a clear error message — rather than letting bad data sneak five layers deep into the model and quietly turn into a confusing `NaN`.

Since we need 28 nearly-identical `V1`...`V28` fields, we generate them in a small loop in code instead of typing out 28 nearly-identical lines by hand — that loop would just be visual noise. The two fields that actually mean something (`Amount`, and an optional `transaction_id` used to match a response back to its request) are written out explicitly, since they deserve the attention.

**One assumption worth stating plainly:** the API expects the caller to already have the 28 PCA-transformed columns, because that's the only form this particular dataset exists in. A real deployment would instead receive raw transaction data and compute the PCA-transformed columns itself, on the server side, before scoring — but the overall shape ("all feature transformation logic lives behind the API, shared from one file") stays exactly the same either way.

## 4. A small but important detail: `def`, not `async def`

If you've read any FastAPI tutorials, you've probably seen `async def` used for route handlers. Ours uses a plain `def score(...)` instead, and that's deliberate.

`async def` is the right tool when a handler spends most of its time *waiting* — for a database, another API, a file over the network. While it waits, FastAPI can go handle other requests. But scoring a transaction with our model is pure CPU work — number crunching, with no waiting involved. If we wrote it as `async def`, that CPU work would block FastAPI's entire request-handling loop for the whole 18ms, freezing every other request. Writing it as a plain `def` tells FastAPI "this is going to sit and think for a bit," and it automatically runs it in a background thread pool instead, keeping the rest of the server responsive.

**Rule of thumb you can reuse elsewhere:** `async def` for work that mostly waits (I/O), plain `def` for work that mostly computes (CPU).

## 5. What you get back from the API

```json
{
  "transaction_id": "tx-201098",
  "risk_score": 0.9956,       // percentile vs. training traffic (Part 2, section 6)
  "raw_score": 0.4231,        // the unprocessed Isolation Forest score, mainly for debugging
  "flagged": true,            // true if risk_score >= risk_threshold
  "risk_threshold": 0.995     // the alert-budget cutoff currently in use, echoed back for transparency
}
```

We return both the raw score *and* a simple yes/no flag on purpose. A more sophisticated consumer (like a system that wants to apply its own custom threshold per merchant) can use `risk_score` directly. A simple consumer that just wants an answer can use `flagged` and not worry about what it means. There's also a `GET /health` endpoint that reports back the model's own training-time metrics — so at any moment, you can ask a running server "which model are you actually running, and how good was it when it was trained?"

## Four things to remember before moving on

1. Route every consumer through one scoring API — it's the single place that can answer "how risky is this?" consistently.
2. Load the model once at startup; every request afterward should only ever touch memory, not disk.
3. Validate incoming data strictly at the boundary, and only hand-write the fields that carry real meaning.
4. CPU-heavy work goes in a plain `def` handler, not `async def` — that keeps the server responsive to everyone else.
