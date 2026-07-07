# Increment 3: Serving — the FastAPI Scoring Service

*Code: `src/api.py`. Run: `uv run uvicorn api:app --app-dir src --port 8000`.*

## 1. Why an API at all — the single scoring authority

The architecture routes *every* score through `POST /score`: the Kafka consumer calls it, ad-hoc tools call it, tests call it. The alternative (each consumer loads the model in-process) is lower-latency but means multiple copies of model-loading, feature-prep, and thresholding logic that can silently diverge. One scoring authority means one place where "what is this transaction's risk?" is answered — independently testable with `curl`, upgradeable without touching consumers.

This mirrors the Stripe Radar shape: scoring is a synchronous service in the payment path; streams and queues are transport around it.

## 2. Load once, score many

Deserializing 300 full-sample trees from `models/model.joblib` takes seconds; scoring takes milliseconds. So the artifact is loaded exactly once, in FastAPI's **lifespan** handler (the modern replacement for `@app.on_event("startup")`), into module-level state. A request never touches disk.

Measured on this machine: **~18 ms per scoring request end-to-end** including HTTP overhead — comfortably real-time for a demo pipeline. (Production systems care about p99 under concurrency, batching, and model quantization; out of scope here.)

## 3. The request schema — validation at the boundary

Pydantic validates every incoming transaction: all 28 V-features required and numeric, `Amount ≥ 0`, optional `transaction_id` echoed back for correlation. Garbage is rejected at the boundary with a structured 422 instead of becoming a NaN five layers deep in numpy.

The V1…V28 fields are generated with `pydantic.create_model` in a loop rather than hand-written — 28 identical field declarations would be pure noise; the two fields with actual semantics (`Amount`, `transaction_id`) are declared explicitly.

**Assumption recorded:** the client sends PCA-transformed features, because that's what this dataset provides. A real deployment would receive raw transaction fields and apply the PCA projection server-side as part of feature prep — the pattern (all transformation behind the API boundary, shared via `scoring.py`) is the same.

## 4. Sync endpoint on purpose

The endpoint is `def score(...)`, not `async def`. sklearn inference is CPU-bound and blocking; declaring it `async` would block FastAPI's event loop for every request. A plain `def` makes FastAPI run it in its threadpool, keeping the loop free. Rule of thumb: **`async def` for I/O-bound handlers, `def` for CPU-bound ones.**

## 5. The response

```json
{
  "transaction_id": "tx-201098",
  "risk_score": 0.9956,       // percentile vs training traffic (docs/02 §5)
  "raw_score": 0.4231,        // raw forest score, for debugging/re-thresholding
  "flagged": true,            // risk_score >= risk_threshold
  "risk_threshold": 0.995     // the deployed alert budget, echoed for transparency
}
```

The API returns both the score *and* the flag: the score lets sophisticated consumers apply their own thresholds (the per-merchant dial); the flag gives simple consumers a decision without needing to know the policy. `GET /health` returns the embedded training metrics, so you can always ask a running service exactly which model it serves and how good it was at training time.

## Key takeaways

1. One scoring authority: every path to a risk score goes through this API.
2. Model loading is startup work; requests only ever hit memory.
3. Validate at the boundary; generate boilerplate fields, declare meaningful ones.
4. CPU-bound handlers are sync `def` — FastAPI threadpools them.
5. Return score + flag + threshold: policy is transparent, consumers choose their sophistication.
