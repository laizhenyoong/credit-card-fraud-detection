# Increment 1: The Dataset and the Problem

*Foundation notes for the fraud-detection API project. Dataset: Kaggle `mlg-ulb/creditcardfraud` (`data/creditcard.csv`).*

## 1. What the data is

Each row is one card transaction from European cardholders over exactly **48 hours** in September 2013 (`Time` runs 0 → 172,792 seconds). **284,807 transactions, 31 columns, zero missing values.**

| Column | Meaning |
|---|---|
| `Time` | Seconds elapsed since the first transaction (an offset, not a timestamp) |
| `V1` … `V28` | Anonymous PCA-transformed features (see §2) |
| `Amount` | Transaction amount in euros |
| `Class` | Label: 1 = confirmed fraud, 0 = legitimate |

**492 frauds out of 284,807 = 0.1727%** — roughly 1 in 580. This number drives every design decision in the project.

## 2. Why the features have no names: PCA

The original features (merchant, card ID, location, …) were too identifying to publish, so the authors released **Principal Component Analysis** transforms instead.

Intuition: picture the data as a point cloud in the original high-dimensional feature space. PCA finds new axes for that cloud — the first axis points in the direction of maximum spread (variance), the second is perpendicular and captures the most *remaining* spread, and so on. Each transaction is then re-expressed as coordinates along these new axes: `V1` is its coordinate along the highest-variance direction, `V2` the next, etc.

PCA's fingerprints are visible in the file: every V column has **mean exactly 0** (PCA centers the data), and standard deviations shrink with the index (V1 std ≈ 1.96, V14 std ≈ 0.96) because each successive component captures less variance by construction.

Consequences:

- **Good for modeling** — components are linearly uncorrelated and centered.
- **Bad for explanation** — a real fraud system needs reason codes ("card-present in Lisbon 40 min after card-present in Oslo"). We can only say "V14 was unusually negative." Interpretability is amputated from this dataset; real systems like Stripe Radar invest heavily in it.

`Time` and `Amount` were left un-transformed — the only two features with real-world meaning.

## 3. The base rate problem: why accuracy is meaningless here

A "classifier" that predicts *everything is legitimate* scores **99.83% accuracy** and catches zero fraud. At this base rate, accuracy tells you nothing. The vocabulary that isn't fooled:

|  | Actually fraud | Actually legit |
|---|---|---|
| **Flagged** | True Positive (TP) | False Positive (FP) |
| **Passed** | False Negative (FN) | True Negative (TN) |

- **Recall** = TP / (TP + FN) — of all the fraud, what fraction did we catch?
- **Precision** = TP / (TP + FP) — of everything we flagged, what fraction was actually fraud?

Worked example — a detector that catches **90% of fraud** with only a **2% false-positive rate** (sounds excellent):

- Fraud caught: 90% × 492 ≈ **443 TP**
- Legit wrongly flagged: 2% × 284,315 ≈ **5,686 FP**
- Precision = 443 / (443 + 5,686) ≈ **7%** — thirteen of fourteen alerts are false alarms.

That is the **base rate problem**: when the target is 1-in-580, even a tiny false-positive *rate* produces a mountain of false positives in absolute terms, because it applies to the enormous legitimate majority.

## 4. The two errors cost differently

- **False negative** (missed fraud): fraud amount + chargeback fees. Fraud amounts are bimodal — median fraud is **€9.25** (card-testing) but the 75th percentile is **€105.89**, max **€2,125**. The cheap test transaction predicts the expensive one coming.
- **False positive** (blocked customer): friction, support cost, sometimes the customer entirely. Merchants often hate this more than modest fraud losses.

There is no universally correct trade-off (Stripe Radar exposes it as a per-merchant threshold dial). Therefore the model outputs a **continuous risk score**, and choosing the alert threshold is a separate, explicit business decision.

## 5. Why anomaly detection when we have labels

On this dataset a supervised gradient-boosted tree would honestly *win*. We choose unsupervised anomaly detection anyway, because it reflects production reality:

1. **Labels arrive late.** Fraud is confirmed via chargebacks — weeks to months. A supervised model learns last quarter's fraud; scoring must happen *now*.
2. **Labels are incomplete.** Undetected fraud is labeled "legitimate," polluting training data in exactly the direction that matters.
3. **Fraud drifts adversarially.** A supervised model recognizes only fraud shapes it has seen; an anomaly detector flags anything unlike normal behavior, including novel attacks.

The anomaly-detection bet: **fraud is rare, and fraud is different** — it lives in low-density regions of feature space. Learn "normal" from the overwhelming majority; flag deviations.

Failure modes (these set our precision ceiling): fraud that mimics normal behavior slips through; legitimate-but-unusual behavior (holiday spree, first large purchase) gets flagged. Unsupervised methods are structurally worse at precision than supervised — the trade for catching the never-before-seen.

**Project discipline:** the model trains on features only and never sees `Class`. Labels are used exclusively for evaluation — a held-out answer key, like auditing a deployed detector months later against confirmed chargebacks.

## 6. Two features that need respect

- **`Time` (48 h, two day/night cycles).** Transaction volume and character differ at 3 AM vs 3 PM. Matters twice: (a) **evaluation** — a random train/test split leaks future information, so we split *temporally* (train on early hours, test on later); (b) **streaming** — the Kafka replay producer will use `Time` to pace the stream, compressing 48 hours into minutes.
- **`Amount`.** Heavily right-skewed: median €22, mean €88, max €25,691. Isolation Forest barely cares; the later autoencoder will need a log transform and scaling.

## 7. What the data actually shows (hands-on)

Generated by `scripts/explore.py` (`uv run scripts/explore.py`).

### Day/night cycle — and fraud doesn't sleep

![Transactions per hour](figures/volume_over_time.png)

Volume swings ~10× between day and night across the two cycles, but fraud keeps coming at 3 AM — so the *fraud rate* is markedly higher at night, when legitimate traffic is thin. This is exactly the kind of regime shift that makes a random train/test split dishonest.

### Fraud amounts are bimodal

![Amount by class](figures/amount_by_class.png)

~26% of all fraud lands in a single bin at ≈ €1 (card-testing), with a second spike at ≈ €100 and a tail past €1,000 (cash-out). Also notable: 27 of 492 frauds (5.5%) have amount €0.00 — authorization checks — versus 0.6% of legitimate transactions. Zero-amount transactions are excluded from the log-scale plot.

### The signal an anomaly detector can exploit

![Feature separation](figures/feature_separation.png)

Ranking the V-features by standardized mean difference between classes: **V17 (7.9), V14 (7.3), V12 (6.3), V10 (5.2)** separate strongly — fraud sits far in the negative tail, well outside where legitimate transactions live. At the other end, V22, V23, V25 carry essentially nothing (sep ≤ 0.1). Fraud really does live in low-density regions of this feature space — the anomaly-detection bet from §5 is visibly true here, and these are the dimensions an Isolation Forest should find easy to split on.

## Key takeaways

1. Accuracy is meaningless at a 0.17% base rate — precision/recall (and later PR curves) replace it.
2. Train unsupervised, evaluate with labels — mimics real fraud-ops reality.
3. The train/test split must be temporal, not random.
4. Output risk scores, not verdicts — thresholding is a business decision.
