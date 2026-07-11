# Part 2: Isolation Forest — What It Is, and Whether It Actually Works

*This is the beginner-friendly version. Code: `src/scoring.py`, `src/train.py`. Run: `uv run src/train.py`.*

If you haven't read Part 1, the short version you need: fraud is rare (0.17%), we don't let the model see the fraud/not-fraud labels during training, and "accuracy" is a useless measure of success here.

## 1. The core idea, with no math first

Most anomaly detection works like this: figure out what "normal" looks like (maybe an average, or a typical range), then measure how far a new point is from that normal. Isolation Forest does something different, and honestly a bit sneaky.

**Question it asks instead: "how many random guesses would it take to separate this one point from everything else?"**

Here's the game, played on a tree:

1. Take all your data points.
2. Pick one column at random. Pick a random cutoff value somewhere in that column's range.
3. Split the data into "below the cutoff" and "above the cutoff."
4. Repeat this splitting process on each half, over and over, until every single point is alone by itself.

Think of it like the game "20 questions," except the questions are totally random ("is your number above 47? is it above 12?") instead of clever. If a point is sitting right in the crowded middle of the data, it takes a lot of random splits before it ends up alone — there are always other similar points nearby to still be grouped with. But if a point is way out in an empty, sparse part of the data, a couple of random splits happen to isolate it almost immediately, purely by luck of the draw.

**That's the whole trick: the number of splits it takes to isolate a point — its "path length" down the tree — is a stand-in for how unusual that point is.** Short path = quick to isolate = probably an outlier. Long path = took forever to isolate = probably sitting in a crowd of similar points.

One tree built from random splits is a noisy, unreliable measurement — you got lucky or unlucky with which random splits happened to get picked. So Isolation *Forest* builds hundreds of these random trees (300, in our case) and averages the path lengths. The randomness cancels out; the signal survives.

## 2. Turning "path length" into a proper score

There's one wrinkle: what counts as a "short" path depends on how much data you have. A dataset of 10 points isolates everything in a couple of splits; a dataset of a million points takes many more splits even for a totally average point. So the raw path length needs to be compared against "how long would we *expect* this to take, for this many data points."

There's a formula for that expected path length (it comes from a data structure called a binary search tree, if you want to look it up), and the final anomaly score compares your point's actual average path length against that expectation. You don't need to memorize the formula — the takeaway is:

- Path about as long as expected → score ≈ 0.5 → nothing unusual.
- Path much shorter than expected → score → 1 → very unusual, flag it.

One implementation detail worth knowing: the scikit-learn library actually returns scores where *higher means more normal* (the opposite of intuitive), so our code in `scoring.py` flips the sign to get "higher = more anomalous," which is what everyone actually wants to reason about.

### Why this particular trick fits our problem

- It never needs labels — matches the rule from Part 1 that training never sees `Class`.
- It doesn't care whether your columns are on similar scales, since every split only looks at one column at a time. (We still apply a log transform to `Amount` — mostly because it helps other techniques later, and it doesn't hurt here.)
- It's fast: trees end up shallow because outliers get isolated quickly, and each new transaction takes microseconds to score.
- Part 1 showed fraud clusters in the sparse tails of a few columns (V10, V12, V14, V17) — that's precisely the shape of thing this algorithm is built to catch.

## 3. What columns actually go into the model

The model sees: `V1` through `V28`, plus a `log_amount` column (a log transform of `Amount`, which tames its lopsided distribution from Part 1 section 6). Two columns are deliberately left out:

- **`Time` is excluded.** Remember, `Time` just counts seconds since the start of *this specific file* — it's not a real clock. If we included it, the model could "cheat" by flagging transactions simply for appearing later in the dataset, which is meaningless. (A more mature system would compute something like *hour-of-day* from a real timestamp instead — noted here as a good next step, not something we've built.)
- **`Class` is excluded, always.** It's the answer key. It only gets used afterward, to grade the model.

The exact code that builds these features lives in one shared file (`scoring.py`), used by *both* training and the live API. This matters more than it sounds: if training and serving computed features slightly differently, the model would be scoring on a subtly different world than it learned from, and you'd never notice until things quietly broke.

## 4. We train on data we know contains hidden fraud — on purpose

The training set is 199,368 transactions from the early part of the file, and it includes 384 real (but unlabeled-to-the-model) fraud cases mixed in — about 0.19% of it. We don't remove them. That's intentional: in a real deployment, you can never fully clean your training data of undetected fraud, because by definition you don't know where it is. So we simulate that honestly.

The good news: the forest barely notices. 0.19% of points is too small a fraction to meaningfully shift where the random splits land, so the presence of a little uncaught fraud doesn't corrupt the model's sense of "normal."

(One technical note for anyone reading the sklearn docs: there's a `contamination` parameter that sounds relevant, but it only controls the cutoff for sklearn's built-in `.predict()` yes/no output. We never call `.predict()` — we use the raw scores from `score_samples` and pick our own cutoff in section 6 — so this parameter doesn't affect anything we do.)

## 5. The split that matters most: time, not shuffle

We train on the first 70% of transactions by time (hours 0 to 36.9) and test on the last 30% (hours 36.9 to 48) — data strictly *after* anything the model trained on, just like real deployment.

To show why this matters, we also ran the "wrong" way — a random shuffle-and-split, which is what most quick tutorials do — and compared:

| Evaluation method | AP score (higher = better) | Precision at a 0.2% alert budget |
|---|---|---|
| Random shuffle (leaky) | **0.323** | 31.8% |
| Split by time (honest) | **0.078** | 4.3% |

(AP, or "average precision," is a single number summarizing how good the model is across every possible threshold — you can read it the same way as a school grade, higher is better, and we'll use it throughout to compare things fairly.)

**The random-shuffle version looks about 4x better than it actually is.** Shuffling lets the model train on some transactions from the same time window it's later tested on — future information leaking backward into training. This is one of the most common mistakes in published anomaly-detection results, and it's easy to miss because the code runs fine and the numbers just look good. From here on, every number in this project comes from the honest, time-based split.

*(For context: a much simpler baseline — just measuring how far each point is from the "average" transaction, accounting for how the columns vary together — scores only 0.034 AP with 0% precision at this same budget. So the Isolation Forest really is doing meaningfully better than a naive approach, even if 0.078 doesn't sound impressive on its own.)*

## 6. Turning a raw score into something a human can read

Raw Isolation Forest scores are just numbers with no natural units, and they shift around every time you retrain. Instead, the API reports a **percentile compared to the training data**: we save all 199,368 training scores inside the model file, sorted. A new transaction's "risk score" is simply: what fraction of training traffic scored *more normal* than this?

- `risk = 0.9973` means: "this transaction is more unusual than 99.73% of everything the model was trained on." You don't need to know anything about forests to understand that sentence.
- This also gives us a very intuitive knob: **"flag the top X% most unusual transactions"** — an alert budget, directly tunable.

## 7. Setting the threshold is a business decision, not a math one

There is no mathematically "correct" cutoff for what counts as risky enough to flag — it depends entirely on how many alerts a human team can actually review, and how much friction the business tolerates. (This is exactly why Stripe's fraud tooling lets each merchant set their own dial.) Here's what different budgets actually produce, measured on our honest held-out test window:

| Alert budget | Risk cutoff | # flagged | True fraud caught | False alarms | Precision | Recall |
|---|---|---|---|---|---|---|
| 0.10% | 0.999 | 61 | 0 | 61 | 0.0% | 0.0% |
| 0.20% | 0.998 | 116 | 5 | 111 | 4.3% | 4.6% |
| **0.50%** | **0.995** | **427** | **52** | **375** | **12.2%** | **48.1%** |
| 1.00% | 0.990 | 893 | 70 | 823 | 7.8% | 64.8% |
| 2.00% | 0.980 | 1,766 | 84 | 1,682 | 4.8% | 77.8% |

We chose **0.5%** as the deployed setting. Looking at the score distribution below, most of the fraud we can actually catch scores just above the 0.99 mark — so tightening the budget down to 0.2% loses almost all of our recall (48% drops to 5%) while barely improving precision. This table is Part 1 section 4's "no free lunch" trade-off, now with real numbers instead of an abstract description.

One subtlety: this budget is set as a percentile of *training* traffic, so the actual number of alerts on new traffic can drift slightly if traffic patterns change — our 0.5% budget produced exactly 0.5% of alerts on the test window, but the 0.2% budget only produced 0.14%, because fraud and volume patterns shifted between the two time windows. A real production system would periodically recheck and adjust this threshold against recent traffic.

![Risk score distribution](figures/score_distribution.png)

![Precision-recall curve](figures/pr_curve.png)

## 8. Things we tried, measured, and learned from

**Changing one setting made a 6x difference in precision.** Isolation Forest has a setting called `max_samples` — how many rows each individual tree gets to look at (trees don't need to see the whole dataset; that's part of what makes them fast). The scikit-learn library defaults this to 256 rows per tree, following the original research paper's recommendation. We measured what happens at different values, on our honest time-based split:

| max_samples (rows per tree) | AP score | Precision at 0.2% budget |
|---|---|---|
| 256 (library default) | 0.044 | 1.2% |
| 2,048 | 0.057 | 4.7% |
| 32,768 | 0.066 | 6.5% |
| all 199,368 rows (what we deployed) | **0.078** | 7.6% |

With only 256 rows per tree, each tree barely gets a glimpse of what "normal" actually looks like across the full dataset — so ordinary-but-rare transactions (an unusually large purchase, a 3 AM shopping spree) end up looking just as "rare" to the tree as actual fraud, and crowd into the top scores where fraud should be. **The lesson: a library's default settings were tuned for whatever dataset the library authors had in mind, not yours.** Always measure before trusting a default.

**A guess we made in Part 1 turned out to be only partly right.** Part 1 predicted that columns V17, V14, V12, and V10 (the ones with the clearest visual separation between fraud and normal) would be what's really driving the forest's scores. We checked this by measuring how strongly the final anomaly score correlates with each individual column. The actual top columns were different: V6, V1, V9, V10, and log_amount.

Why the mismatch? Partly because checking "correlation with one column at a time" is a crude way to inspect a score that's really looking at combinations of *all* 29 columns at once. But partly it's a real and useful finding: the forest pays attention to any column with a lot of spread-out values, not specifically the columns that happen to separate fraud from normal. That means its top-scoring transactions include some expensive-but-completely-legitimate outliers alongside real fraud. This is a concrete, measured example of the weakness flagged in Part 1 section 5: **an anomaly detector finds "unusual," and fraud is only a subset of "unusual."** The two overlap, but not perfectly — and that overlap gap is exactly what limits our precision ceiling.

## 9. What actually gets saved after training

Training produces one file, `models/model.joblib` (a format built for saving numpy-heavy objects like sklearn models — think of it as a smarter, more efficient version of Python's built-in `pickle`). It contains:

- `model` — the 300 trained trees
- `reference_scores` — the sorted list of 199k training scores, needed to compute percentile risk (section 6)
- `risk_threshold` — 0.995, our chosen alert-budget cutoff
- `feature_columns` — the exact list of expected input columns, so the serving code can double check it's getting what it expects
- `metrics` — a summary of how well the model performed during evaluation (also saved separately as human-readable `models/metrics.json`)

Everything the live API needs to score a transaction is in this one file. The API doesn't need to know anything about how training happened — it just loads the file and uses it.

## The five things to remember before moving on

1. Isolation Forest scores things by **how easy they are to isolate with random splits** — unusual points get isolated fast.
2. **The single biggest source of fake-looking good results in anomaly detection is evaluating with a shuffled split.** Our honest, time-based split showed a 4x drop from the shuffled version.
3. There's no "correct" threshold — only a chosen trade-off between how much you catch and how many false alarms you tolerate. Percentile scores turn that trade-off into a simple dial.
4. Library defaults are not automatically right for your data — checking `max_samples` was worth a 6x precision gain here.
5. This kind of detector finds "unusual," not "fraudulent" — 12% precision at 48% recall is the honest ceiling for this approach, and it's the number the next technique (an autoencoder, in a future part) would need to beat.
