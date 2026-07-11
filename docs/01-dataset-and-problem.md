# Part 1: The Dataset and the Problem (Explained from Scratch)

*This is the beginner-friendly version of these notes. It assumes you know basic Python but nothing about machine learning yet. Dataset: Kaggle `mlg-ulb/creditcardfraud` (`data/creditcard.csv`).*

## Before anything else: what are we actually trying to do?

We have a spreadsheet of 284,807 real credit card transactions. Some are fraud, most aren't. We want to build a system that looks at a new transaction and says "this looks suspicious" or "this looks normal."

That's it. Everything below is just the details of doing that honestly.

## 1. What's in the spreadsheet

Every row is one transaction, collected over **48 hours** in September 2013. The `Time` column counts seconds since the very first transaction (0 to 172,792) — it's a stopwatch, not a clock, so it doesn't tell you if something happened at 3 AM or 3 PM in real life, only how far into the 48-hour window it was.

| Column | What it means |
|---|---|
| `Time` | Seconds since the first transaction in the file |
| `V1` … `V28` | 28 numeric columns describing the transaction (explained below — this is the confusing part) |
| `Amount` | How much money, in euros |
| `Class` | The answer key: 1 = confirmed fraud, 0 = normal |

Out of 284,807 transactions, only **492 are fraud**. That's 0.17%, or about 1 in every 580 transactions. Keep that number in your head — almost every design decision later in this project traces back to it.

## 2. Why are the columns just called "V1" to "V28"?

**First principle: if you publish real transaction data, you leak private information** — where someone shopped, how much they spend, what bank they use. So the people who built this dataset didn't publish the raw columns. Instead they ran a technique called **PCA (Principal Component Analysis)** on the original data and published the output of that instead.

Here's PCA with no math, just the idea:

> Imagine plotting every transaction as a dot in space, using the *original* features (merchant type, location, card age, whatever they were). That cloud of dots has some shape — it's probably stretched out more in some directions than others, like a squashed rugby ball rather than a perfect sphere.
>
> PCA finds the direction the cloud is *most* stretched out in, and calls that "axis 1." Then it finds the next-most-stretched direction that's at a right angle to the first one, and calls that "axis 2." It keeps going. These new axes are combinations of the original columns — nobody can reverse-engineer "was this a grocery store" from them.
>
> `V1` is just: "where does this transaction land on axis 1?" `V2` is the same for axis 2, and so on.

You don't need to know the formula to use this dataset — you just need to know **why the columns are meaningless to a human but still useful to a computer**. The computer can still measure "is this point far from where most points sit," it just can't tell you *why* in plain English.

That trade-off matters: a real fraud team wants to say "we blocked this because the card was used in two countries 40 minutes apart." With PCA'd data, the best we can say is "V14 was unusually negative" — true, but useless to a human reviewer. This is a real limitation of the dataset, not something we can fix later.

`Time` and `Amount` were left alone — they're the only two columns that still mean something literal.

## 3. Why "99.8% accurate" is a meaningless brag here

Here's a thought experiment. Write a one-line program:

```python
def is_fraud(transaction):
    return False  # never flag anything
```

Run it on this dataset. It's right 284,315 times out of 284,807. That's **99.83% accuracy** — and it catches exactly zero fraud. It is a useless program with an impressive-sounding number attached.

This happens whenever the thing you're looking for is rare. **First principle: when positives are rare, accuracy measures how well you predicted the majority class, which tells you nothing about the minority class you actually care about.**

So we need better vocabulary. Every prediction lands in one of four boxes:

|  | Actually fraud | Actually normal |
|---|---|---|
| **We flagged it** | ✅ True Positive | ❌ False Positive |
| **We let it through** | ❌ False Negative | ✅ True Negative |

From those four boxes, two numbers actually matter:

- **Recall**: of all the real fraud that happened, what fraction did we catch? (TP / all actual fraud)
- **Precision**: of everything we flagged, what fraction was actually fraud? (TP / everything flagged)

You can think of it like a smoke detector. Recall is "did it go off during every real fire?" Precision is "when it went off, was there actually a fire, or did you just burn toast?" A detector that screams at every puff of steam has great recall and terrible precision.

**A worked example, so this isn't abstract.** Suppose someone builds a detector that catches 90% of fraud, with a false-alarm rate of just 2%. Sounds great, right?

- Fraud caught: 90% of 492 ≈ **443 true positives**
- Normal transactions wrongly flagged: 2% of 284,315 ≈ **5,686 false positives**
- Precision = 443 / (443 + 5,686) ≈ **7%**

Thirteen out of every fourteen alerts would be false alarms. A 2% false-positive *rate* sounds tiny, but it's 2% of an enormous pile of normal transactions, so in raw numbers it swamps the real fraud. **This is the base rate problem**: when the thing you're hunting is 1-in-580, even a small error rate on the "normal" side produces a mountain of false alarms in absolute terms.

## 4. Not all mistakes cost the same

Two ways to be wrong, two different price tags:

- **Miss real fraud** (false negative): you lose the transaction amount, plus fees. Fraud amounts vary a lot — the typical (median) fraud is only **€9.25** (criminals testing if a stolen card still works) but the top quarter of frauds are **€105.89 or more**, up to €2,125. The cheap test charge is often a warning sign that a bigger one is coming.
- **Block a real customer** (false positive): the customer is annoyed, calls support, or leaves entirely. Businesses often hate this *more* than a moderate amount of fraud loss — an angry customer costs more than €9.25 in goodwill.

There's no single "correct" balance between these two — it depends on the business. (Stripe's fraud product literally gives merchants a dial to set this themselves.) Because of that, **our model won't output a yes/no verdict — it outputs a risk score from 0 to 1**, a measure of "how weird is this," and picking the cutoff for "weird enough to flag" is a separate decision we make explicitly later (Part 2, section 6).

## 5. We have the answer key (`Class`) — so why not just use it?

Good question. If we know which transactions were fraud, why not train a normal classifier that learns "fraud looks like this"? That's called **supervised learning**, and on this exact dataset it would honestly score *better* than what we're about to build.

We're deliberately building something harder — an **anomaly detector** that never looks at `Class` during training — because it matches how fraud detection actually works in the real world:

1. **The answer key arrives late.** You only find out a transaction was fraud when the customer disputes the charge — weeks or months later. A model trained on "confirmed fraud" is always learning last quarter's tricks, but has to score transactions happening *right now*.
2. **The answer key is wrong on purpose (sort of).** Fraud nobody caught gets recorded as "legitimate." Your training data is quietly contaminated with real fraud wearing a "normal" label.
3. **Fraud adapts.** A model trained to recognize specific fraud patterns only catches things that look like the fraud it already knows. Criminals change tactics precisely to avoid this.

So instead we make a bet: **fraud is rare, and fraud looks different from normal behavior.** If that bet holds, we can learn what "normal" looks like from the huge pile of (mostly legitimate) data, without ever needing labels, and just flag anything that doesn't fit the pattern. This is called **anomaly detection** or **unsupervised learning** — "unsupervised" because there's no answer key involved in training.

This has a real weakness, and it's worth naming honestly: fraud that *behaves* normally will slip through, and normal-but-unusual behavior (you go on holiday and suddenly spend triple your usual amount) will get flagged for no good reason. Anomaly detectors are structurally worse at precision than a well-trained supervised model — that's the price for being able to catch fraud you've never seen before.

**Rule we follow for the rest of this project:** the model trains on features only, never on `Class`. Labels get used exactly once — after training, to grade how well it did. It's the same relationship a real fraud team has with confirmed chargebacks: they arrive after the fact, purely to check your work.

## 6. Two columns that will bite you if you're not careful

- **`Time` spans 48 hours — two full day/night cycles.** Transaction volume and behavior at 3 AM look nothing like 3 PM. This matters in two places: **(a) evaluation** — if you randomly shuffle rows into train/test sets, some "future" transactions leak into training, which quietly makes your model look better than it really is. We split by time instead — train on the early hours, test on the later ones — the same way you'd actually deploy this (you can only ever train on the past). **(b) streaming** — later, when we replay this data like a live feed (Part 4), we use `Time` to control the pace, so a demo "day" doesn't just play back at a random speed.
- **`Amount` is heavily lopsided.** Most transactions are small (median €22) but a few are huge (max €25,691), which drags the average up to €88. A few algorithms care about this shape and need the numbers "squashed" with a log transform before training; Isolation Forest (Part 2) mostly doesn't care, but we do it anyway since it's cheap and helps a little.

## 7. Let's actually look at the data

These charts come from `scripts/explore.py` — run `uv run scripts/explore.py` yourself to regenerate them.

### Fraud doesn't take a break at night

![Transactions per hour](figures/volume_over_time.png)

Total traffic swings about 10x between day and night. But fraud keeps arriving at roughly the same rate around the clock — which means, at 3 AM when almost nobody is buying anything, a much *larger share* of what little traffic exists is fraudulent. If you trained a model that only knows "daytime" patterns, it would be blind to this. This is exactly why a random shuffle-and-split is dishonest: it lets the model peek at "later" data during training and hides this problem.

### Fraud amounts cluster in two very different places

![Amount by class](figures/amount_by_class.png)

About a quarter of all fraud is for roughly €1 — that's not a typo, criminals run tiny "does this stolen card still work" test charges before the real theft. There's a second cluster around €100, and a long tail past €1,000. Also curious: 27 of the 492 frauds (5.5%) are for exactly €0.00 — a card being validated with no real charge — versus only 0.6% of legitimate transactions. (Those €0 rows are left out of this particular chart since it uses a log scale, which can't show zero.)

### The clue an anomaly detector can actually use

![Feature separation](figures/feature_separation.png)

For each of the 28 mystery columns, we can measure "how differently does this column behave for fraud vs. normal transactions." Four columns stand out: **V17, V14, V12, V10** — fraud transactions sit way out in the low end of these columns, far from where normal transactions cluster. Three other columns (V22, V23, V25) show basically no difference at all.

This is the anomaly-detection bet from section 5, made visible: fraud really does live in a sparse, unusual corner of this data. These four columns are exactly the kind of signal an Isolation Forest (next doc) is built to exploit.

## The four things to remember before moving on

1. **Accuracy is a trap here.** With fraud at 0.17%, a model can be 99.8% "accurate" and useless. Use precision and recall instead.
2. **We train without the answer key, and only check our work with it afterward.** This mirrors how real fraud detection has to work.
3. **Split by time, never shuffle.** Shuffling leaks the future into training and lies to you about how good your model is.
4. **The model's job is to output a risk score, not a verdict.** Deciding what counts as "risky enough" is a separate, human decision — covered in Part 2.
