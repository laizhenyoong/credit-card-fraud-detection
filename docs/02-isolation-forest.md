# Increment 2: Isolation Forest — Theory, Training, Honest Evaluation

*Code: `src/scoring.py`, `src/train.py`. Run: `uv run src/train.py`.*

## 1. The idea: anomalies are easy to isolate

Most anomaly detectors model what "normal" looks like and measure distance from it. Isolation Forest (Liu, Ting & Zhou, 2008) inverts the question: **how many random cuts does it take to separate this point from everything else?**

Build a tree by recursively picking a random feature and a random split value between that feature's min and max, until every point sits alone in its own leaf. A point in the dense middle of the data needs many cuts before it's separated from its neighbors. A point far out in a sparse region gets isolated after just a few. **Path length — root to leaf — is the anomaly signal**: short path = easy to isolate = anomalous.

One random tree is a weak, noisy measurement; the forest averages path lengths over hundreds of trees (we use 300) so the noise cancels.

### The score formula

Average path lengths need normalization: deeper trees are expected when there's more data. For a sample of size *n*, the expected path length of a random search-tree is

> c(n) = 2·H(n−1) − 2(n−1)/n  (H = harmonic number, ≈ ln(n) + 0.577)

and the anomaly score of point *x* is

> s(x) = 2^(−E[h(x)] / c(n))

where E[h(x)] is x's mean path length over trees. Read it as: *path as long as expected for a random point → s ≈ 0.5 (unremarkable); path much shorter than expected → s → 1 (anomalous)*. sklearn's `score_samples` returns a shifted variant where **higher = more normal**, so `scoring.py` negates it to get "higher = more anomalous."

### Why it fits this problem

- **No labels needed** — matches our discipline: `Class` is never seen at training time.
- **No distance metric or scaling assumptions** — splits are per-feature, so a skewed `Amount` doesn't distort anything (we still log it, mainly for the later autoencoder's benefit and for cheaper splits).
- **Fast** — trees are shallow (anomalies terminate early), scoring is microseconds.
- Increment 1 showed fraud sits in low-density tails of V10/V12/V14/V17 — exactly the geometry the algorithm exploits.

## 2. What we feed it

`FEATURE_COLUMNS` = V1…V28 + `log_amount` (= log1p(Amount)). Two deliberate exclusions:

- **`Time` is excluded.** It's an offset from the start of *this dataset* — a future transaction's "Time" has no comparable meaning. Including it would let the forest isolate transactions merely for being late in the file. (A real system would engineer *hour-of-day* instead; noted as future work.)
- **`Class` is excluded**, permanently. Labels are for evaluation only.

Feature preparation lives in `scoring.py`, imported by *both* `train.py` and the API — the transformation applied at serving time cannot drift from the one used at training time, because it is the same function.

## 3. Training on polluted data — the contamination question

We train on all 199,368 transactions of the training window, **including its 384 unlabeled-to-us frauds** (~0.19%). That's realistic: production training data always contains undetected fraud. The forest tolerates it: 0.19% of points can't meaningfully shift where random splits land.

sklearn's `contamination` parameter only sets the cutoff used by `.predict()`'s built-in binary labels. We never call `.predict()` — we take continuous scores from `score_samples` and choose our own threshold (§6) — so the parameter is irrelevant to us.

## 4. The temporal split, and what it exposed

Train = first 70% of transactions (hours 0–36.9), test = last 30% (hours 36.9–48). The test window is strictly in the model's future.

We also measured what the usual shuffled random split would have reported:

| Evaluation | AP (PR-AUC) | precision @ 0.2% budget |
|---|---|---|
| Random split (leaky — what most Kaggle notebooks do) | **0.323** | 31.8% |
| Temporal split (honest) | **0.078** | 4.3% |

**The leaky evaluation overstates performance ~4×.** With a random split, the model trains on transactions from the same hours it's tested on — day-2 patterns leak into training. Published results on this dataset are routinely inflated this way. The temporal number is the one that predicts deployed behavior; it's the only one we report from here on.

*(Baseline sanity check: a Mahalanobis-distance detector — "flag points far from the training mean, accounting for covariance" — scores AP 0.034 with 0% precision at budget. The forest's tree-structured, local view of density is genuinely earning its keep.)*

## 5. From raw score to risk score: the percentile trick

Raw forest scores are unitless and shift when the model is retrained. The API instead reports an **empirical percentile against training traffic**: sort all 199k training scores (stored in the model artifact), and a new transaction's risk is the fraction of training traffic that scored more normal.

- `risk = 0.9973` literally means "more anomalous than 99.73% of the traffic the model was trained on" — interpretable without knowing anything about forests.
- The threshold becomes an **alert-budget knob**: flagging at risk ≥ 0.995 targets ~0.5% of traffic flagged.

## 6. Choosing the threshold = spending an alert budget

There is no "correct" threshold — it's a business decision about review capacity and friction tolerance (Stripe Radar exposes it as a merchant-facing dial). Measured on the held-out window:

| alert budget | risk ≥ | flagged | TP | FP | precision | recall |
|---|---|---|---|---|---|---|
| 0.10% | 0.999 | 61 | 0 | 61 | 0.0% | 0.0% |
| 0.20% | 0.998 | 116 | 5 | 111 | 4.3% | 4.6% |
| **0.50%** | **0.995** | **427** | **52** | **375** | **12.2%** | **48.1%** |
| 1.00% | 0.990 | 893 | 70 | 823 | 7.8% | 64.8% |
| 2.00% | 0.980 | 1,766 | 84 | 1,682 | 4.8% | 77.8% |

We deploy **0.5%**: the score distribution (below) shows most catchable fraud piles up just above risk 0.99, so tightening to 0.2% loses almost all recall (48% → 5%) for very little precision. This is the precision/recall trade-off from increment 1 §4, now with real numbers attached.

Note the budget is set as a *training-traffic* percentile, so the realized alert rate drifts with the traffic (the test window actually flags 427 = 0.5%, but the 0.2% row flags only 0.14%). A production system would recalibrate the threshold on a rolling window of recent traffic.

![Risk score distribution](figures/score_distribution.png)

![Precision-recall curve](figures/pr_curve.png)

## 7. Experiment log — decisions that came from measurements

**`max_samples` matters enormously here.** sklearn defaults to subsampling 256 rows per tree (the paper's recommendation, meant to avoid "swamping"). Measured on the temporal split:

| max_samples | AP | precision @ 0.2% budget |
|---|---|---|
| 256 (sklearn default) | 0.044 | 1.2% |
| 2,048 | 0.057 | 4.7% |
| 32,768 | 0.066 | 6.5% |
| all rows (deployed) | **0.078** | 7.6% |

With 256-row subsamples the trees never see enough of the dense legitimate mass to learn its shape, so ordinary-but-rare legit transactions (huge amounts, 3 AM activity) crowd the top scores. Lesson: **library defaults encode someone else's dataset**; measure, don't trust.

**A failed prediction, honestly reported.** Increment 1 predicted the forest's score would be driven by V17/V14/V12/V10 (the strongest per-feature class separators). Measured Spearman correlation of the anomaly score with individual features says otherwise: V6 (0.32), V1 (0.30), V9 (0.21), V10 (0.20), log_amount (0.20). Partly this is because a per-feature correlation is a crude probe of a multivariate score; partly it's real — the forest gives attention to *all* high-variance directions, not just the fraud-separating ones, and that's exactly why its top 0.1% contains expensive-but-legit outliers. An unsupervised detector finds *unusual*, not *fraudulent*; those overlap imperfectly. This gap is the structural precision ceiling from increment 1 §5, observed in the wild.

## 8. What's in the model artifact

`models/model.joblib` (joblib because sklearn objects are numpy-heavy; pickle-compatible but with efficient array storage):

- `model` — the fitted forest
- `reference_scores` — sorted training scores for the percentile risk mapping
- `risk_threshold` — 0.995 (the deployed alert budget)
- `feature_columns` — schema check for serving
- `metrics` — evaluation summary (also in `models/metrics.json`, human-readable)

Everything the API needs travels in one file; the API has no knowledge of how the model was trained.

## Key takeaways

1. Isolation Forest scores by *ease of isolation* — short random-split paths = anomalous.
2. Evaluation leakage is the biggest lie in anomaly-detection results: temporal split cut reported performance 4×.
3. Thresholds are business decisions; percentile risk scores turn them into an alert-budget dial.
4. Defaults (`max_samples=256`) are not neutral — measuring them was worth a 6× precision improvement.
5. Unsupervised detection finds *unusual*, not *fraud* — the 12% precision at 48% recall ceiling is structural, and the honest baseline for the autoencoder to beat.
